"""Tests for device-resident `RunModel.apply` on the stub model. Needs no GPU."""

import sys
import unittest
from unittest import mock

import numpy as np

from colabfold_opt import device_resident, modes, registry, stack
from colabfold_opt.tests import _stubs

try:
    from opt_core.mem.rowpair_jax import alphafold as _recipe

    HAVE_RECIPE = True
except ImportError:
    _recipe = None
    HAVE_RECIPE = False


def stock_round_trip(out):
    """Convert each leaf to float16, as in model.py:165-171 `_jnp_to_np`."""
    for k, v in out.items():
        out[k] = stock_round_trip(v) if isinstance(v, dict) else np.asarray(v, np.float16)
    return out


class TestResidentApply(unittest.TestCase):
    def setUp(self):
        stack.reset_for_tests()
        device_resident.reset_for_tests()
        self.mods, self.saved = _stubs.install()
        self.model = self.mods["alphafold.model.model"]
        self.Stock = self.model.RunModel

    def tearDown(self):
        _stubs.remove(self.saved)
        device_resident.reset_for_tests()
        stack.reset_for_tests()

    def test_enable_rebinds_with_the_marker_and_is_idempotent(self):
        self.assertFalse(device_resident.marker_present(self.model))
        self.assertTrue(device_resident.enable(self.model))
        first = self.model.RunModel
        self.assertTrue(device_resident.enable(self.model))
        self.assertIs(self.model.RunModel, first)
        self.assertTrue(getattr(first, device_resident.MARKER))
        self.assertTrue(issubclass(first, self.Stock))
        self.assertEqual(
            (first.__name__, first.__qualname__, first.__module__),
            ("RunModel", self.Stock.__qualname__, self.Stock.__module__),
        )
        self.assertTrue(device_resident._STATE["enabled"])
        self.assertTrue(registry.marker_present(modes.HOST_LEVER))
        self.assertEqual(registry.applied()[modes.HOST_LEVER], True)

    def test_recycles_upload_once_and_match_stock_bit_for_bit(self):
        device_resident.enable(self.model)
        params_1 = {
            "evoformer": {"w": np.arange(6, dtype=np.float32).reshape(2, 3)},
            "head": {"b": np.ones(2, np.float32)},
        }
        params_2 = {
            "evoformer": {"w": np.arange(6, dtype=np.float32).reshape(2, 3) * 2},
            "head": {"b": np.ones(2, np.float32)},
        }
        feat = {"msa": np.arange(8, dtype=np.int32).reshape(2, 4), "seq_mask": np.ones(2, np.float32)}
        # Upstream's initial recycling inputs (float16 and float64).
        prev0 = {"prev_pair": np.zeros((2, 2), np.float16), "prev_pos": np.zeros((2, 3))}
        runner, ref = self.model.RunModel(params=params_1), self.Stock(params=params_1)
        runner.apply.resident = True
        st = device_resident._STATE
        out = runner.apply(runner.params, None, {**feat, "prev": prev0})
        want = stock_round_trip(ref.apply(ref.params, None, {**feat, "prev": prev0}))
        self.assertEqual((st["calls"], st["uploads"], st["hits"]), (1, 6, 0))
        self.assert_same_tree(out, want)
        prev = out.pop("prev")
        want_prev = want.pop("prev")
        out = runner.apply(runner.params, None, {**feat, "prev": prev})
        want = stock_round_trip(ref.apply(ref.params, None, {**feat, "prev": want_prev}))
        self.assertEqual((st["calls"], st["uploads"], st["hits"]), (2, 6, 6))
        self.assert_same_tree(out, want)
        passed = runner.APPLY_ARGS[-1]
        jax = sys.modules["jax"]
        self.assertTrue(all(isinstance(v, jax.Array) for v in _stubs._leaves(passed[0])))
        self.assertTrue(all(isinstance(v, jax.Array) for v in _stubs._leaves(passed[2])))
        runner.params = params_2
        prev = out.pop("prev")
        ref.params = params_2
        ref_prev = want.pop("prev")
        out = runner.apply(runner.params, None, {**feat, "prev": prev})
        self.assertEqual((st["calls"], st["uploads"], st["hits"]), (3, 8, 10))
        want = stock_round_trip(ref.apply(ref.params, None, {**feat, "prev": ref_prev}))
        self.assert_same_tree(out, want)
        self.assertGreater(st["fetched_bytes"], 0)
        self.assertEqual(st["fetched_bytes"] % 2, 0)

    def test_outputs_are_host_float16_and_stock_asarray_is_the_identity(self):
        device_resident.enable(self.model)
        runner = self.model.RunModel(params={"w": np.ones(3, np.float32)})
        runner.apply.resident = True
        out = runner.apply(runner.params, None, {"prev": {}})
        for v in _stubs._leaves(out):
            self.assertIsInstance(v, np.ndarray)
            self.assertEqual(v.dtype, np.float16)
            self.assertIs(np.asarray(v, np.float16), v)
        self.assertEqual(out["ranking_confidence"].shape, ())
        self.assertEqual(out["aatype"].tolist(), [0.0, 1.0])

    def test_traced_call_passes_through(self):
        device_resident.enable(self.model)
        runner = self.model.RunModel(params={})
        inner = runner.apply._device_resident_inner
        runner.apply = device_resident._wrap_apply(
            lambda p, k, b: {"x": 1.5, "y": {"z": "abstract"}}, sys.modules["jax"], sys.modules["jax.numpy"]
        )
        runner.apply.resident = True
        self.assertEqual(runner.apply({}, None, {}), {"x": 1.5, "y": {"z": "abstract"}})
        self.assertTrue(callable(inner))

    def assert_same_tree(self, got, want):
        self.assertEqual(sorted(got), sorted(want))
        for k in want:
            if isinstance(want[k], dict):
                self.assert_same_tree(got[k], want[k])
            else:
                self.assertEqual(got[k].dtype, np.float16, k)
                self.assertEqual(want[k].dtype, np.float16, k)
                self.assertEqual(got[k].tobytes(), want[k].tobytes(), k)
                self.assertEqual(got[k].shape, want[k].shape, k)


@unittest.skipUnless(HAVE_RECIPE, "needs opt_core.mem.rowpair_jax (the n_gpu core)")
class TestMeshBinding(unittest.TestCase):
    def setUp(self):
        stack.reset_for_tests()
        device_resident.reset_for_tests()
        self.mods, self.saved = _stubs.install()
        self.model = self.mods["alphafold.model.model"]

    def tearDown(self):
        _stubs.remove(self.saved)
        device_resident.reset_for_tests()
        stack.reset_for_tests()

    def test_a_runner_built_under_a_mesh_binds_its_apply_through_jit_sharded(self):
        sentinel = object()
        calls = []

        def recorder(apply, rmesh, n_args=None):
            calls.append((apply, rmesh, n_args))
            return apply

        with mock.patch.object(_recipe, "jit_sharded", create=True, side_effect=recorder):
            device_resident.set_mesh(sentinel)
            device_resident.enable(self.model)
            runner = self.model.RunModel(config=None, params={"w": np.ones(3, np.float32)})
        self.assertEqual(len(calls), 1)
        bound_apply, rmesh, n_args = calls[0]
        self.assertIs(rmesh, sentinel)
        self.assertEqual(n_args, 3)
        self.assertIs(runner.apply._device_resident_inner, bound_apply)
        self.assertEqual(runner.APPLY_ARGS, [])
        bound_apply({}, None, {"prev": {}})
        self.assertEqual(len(runner.APPLY_ARGS), 1)

    def test_no_mesh_never_calls_the_recipe(self):
        with mock.patch.object(
            _recipe, "jit_sharded", create=True, side_effect=AssertionError("jit_sharded called at P = 1")
        ) as js:
            device_resident.enable(self.model)
            runner = self.model.RunModel(config=None, params={"w": np.ones(3, np.float32)})
            out = runner.apply(runner.params, None, {"prev": {}})
        js.assert_not_called()
        self.assertEqual(len(runner.APPLY_ARGS), 1)
        self.assertEqual(out["aatype"].tolist(), [0.0, 1.0])
        self.assertIsNone(device_resident._MESH["rmesh"])


class TestDeferredFetch(unittest.TestCase):
    """Test deferred fetching of `RunModel` outputs across recycles."""

    def setUp(self):
        stack.reset_for_tests()
        device_resident.reset_for_tests()
        self.mods, self.saved = _stubs.install()
        self.model = self.mods["alphafold.model.model"]
        self.Stock = self.model.RunModel
        self.params = {
            "evoformer": {"w": np.arange(6, dtype=np.float32).reshape(2, 3)},
            "head": {"b": np.ones(2, np.float32)},
        }
        self.feat = {"msa": np.arange(8, dtype=np.int32).reshape(2, 4), "seq_mask": np.ones(2, np.float32)}

    def tearDown(self):
        _stubs.remove(self.saved)
        device_resident.reset_for_tests()
        stack.reset_for_tests()

    @staticmethod
    def same(a, b):
        if isinstance(b, dict):
            return type(a) is dict and sorted(a) == sorted(b) and all(TestDeferredFetch.same(a[k], b[k]) for k in b)
        return isinstance(a, np.ndarray) and a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()

    # Treat the predict loop and callback as upstream's.
    @mock.patch.object(device_resident.edits, "replaced", lambda *f: False)
    def run_both(self, **kw):
        device_resident.enable(self.model)
        seen, seen_ref = [], []

        def cb(store):
            def f(result, r):
                store.append(
                    (
                        r,
                        float(result["mean_plddt"]),
                        float(result["ranking_confidence"]),
                        "tol" in result and float(result["tol"]),
                        result["structure_module"]["final_atom_positions"].tobytes(),
                    )
                )

            return f

        got, r = self.model.RunModel(params=self.params).predict(self.feat, random_seed=0, callback=cb(seen), **kw)
        want, r_ref = self.Stock(params=self.params).predict(self.feat, random_seed=0, callback=cb(seen_ref), **kw)
        return got, want, r, r_ref, seen, seen_ref

    def test_predict_returns_stocks_bytes_in_plain_dicts_fetching_scalars_per_recycle(self):
        got, want, r, r_ref, seen, seen_ref = self.run_both()
        self.assertEqual((r, r_ref), (3, 3))
        self.assertTrue(self.same(got, want))
        self.assertEqual(seen, seen_ref)
        st = device_resident._STATE
        self.assertEqual((st["fetch"], st["deferred_fetches"], st["calls"]), ("last", 4 + 1, 4))
        self.assertEqual((st["uploads"], st["hits"]), (6, 18))
        self.assertGreater(st["deferred"], 0)
        self.assertIs(type(got["structure_module"]), dict)
        self.assertIs(type(got["distogram"]), dict)

    def test_representations_read_prev_through_the_deferred_dict(self):
        got, want, r, r_ref, seen, seen_ref = self.run_both(return_representations=True)
        self.assertTrue(self.same(got, want))
        self.assertEqual(seen, seen_ref)
        self.assertIs(type(got["representations"]), dict)

    def test_save_recycles_on_the_command_line_fetches_each_call_whole(self):
        with mock.patch.object(sys, "argv", ["colabfold_batch", "in.a3m", "out", "--save-recycles"]):
            got, want, r, r_ref, seen, seen_ref = self.run_both()
        st = device_resident._STATE
        self.assertEqual((st["fetch"], st["deferred"], st["deferred_fetches"]), ("each", 0, 0))
        self.assertTrue(self.same(got, want))
        self.assertEqual(seen, seen_ref)
        self.assertEqual(device_resident.fetch_policy(["x.a3m", "o", "--save-all"]), "each")
        self.assertEqual(device_resident.fetch_policy(["x.a3m", "o", "--num-recycle", "3"]), "last")

    def test_deferred_dict_plain_operations_never_fetch_and_reads_fetch_once(self):
        device_resident.enable(self.model)
        runner = self.model.RunModel(params=self.params)
        runner.apply.resident = True
        out = runner.apply(
            runner.params,
            None,
            {**self.feat, "prev": {"prev_pair": np.zeros((2, 2), np.float16), "prev_pos": np.zeros((2, 3))}},
        )
        st = device_resident._STATE
        before = st["fetched_bytes"]
        self.assertIsInstance(out, device_resident._Deferred)
        for k, v in out.items():
            if not isinstance(v, dict):
                self.assertIs(np.asarray(v, np.float16), v)
                out[k] = np.asarray(v, np.float16)
        prev = out.pop("prev")
        self.assertEqual(st["fetched_bytes"], before)
        self.assertIsInstance(prev, device_resident._Deferred)
        self.assertEqual(sorted(prev._dev), ["prev_pair", "prev_pos"])
        self.assertEqual(float(out["ranking_confidence"]), 0.25 + 15 + 2)  # 0-d leaves are fetched with each call.
        logits = out.pop("distogram")
        self.assertIsInstance(logits, device_resident._Deferred)
        self.assertEqual(list(logits._dev), ["logits"])
        self.assertEqual(st["fetched_bytes"], before)
        a = out["aatype"]
        self.assertEqual(a.tolist(), [0.0, 1.0])
        self.assertGreater(st["fetched_bytes"], before)
        b2, n2 = st["fetched_bytes"], st["deferred_fetches"]
        self.assertIs(out["aatype"], a)
        self.assertEqual(out["structure_module"]["final_atom_positions"].dtype, np.float16)
        self.assertEqual((st["fetched_bytes"], st["deferred_fetches"]), (b2, n2))
        self.assertEqual(sorted(prev._dev), ["prev_pair", "prev_pos"])
        popped = out.pop("mean_plddt")
        self.assertEqual(float(popped), 80.0)
        self.assertAlmostEqual(float(logits["logits"][0, 0, 0]), float(np.float16(1 / 3)))
        self.assertEqual(st["deferred_fetches"], n2 + 1)
        plain = device_resident.materialize(out)
        self.assertIs(type(plain), dict)
        self.assertIs(type(plain["structure_module"]), dict)
        self.assertEqual(plain["structure_module"]["final_atom_positions"].dtype, np.float16)

    def test_dm_tree_map_structure_rebuilds_a_filled_mapping(self):
        try:
            import tree as dm_tree
        except ImportError:
            self.skipTest("dm-tree not installed")
        device_resident.enable(self.model)
        runner = self.model.RunModel(params=self.params)
        runner.apply.resident = True
        out = runner.apply(
            runner.params,
            None,
            {**self.feat, "prev": {"prev_pair": np.zeros((2, 2), np.float16), "prev_pos": np.zeros((2, 3))}},
        )
        self.assertIsInstance(out, device_resident._Deferred)
        shapes = dm_tree.map_structure(lambda v: v.shape, out)
        want = dm_tree.map_structure(
            lambda v: v.shape,
            device_resident.materialize(
                runner.apply(
                    runner.params,
                    None,
                    {**self.feat, "prev": {"prev_pair": np.zeros((2, 2), np.float16), "prev_pos": np.zeros((2, 3))}},
                )
            ),
        )
        self.assertTrue(shapes)
        self.assertEqual({k: v for k, v in shapes.items()}, want)
        self.assertEqual(shapes["structure_module"]["final_atom_positions"], (2, 2, 3))
        self.assertEqual(shapes["ranking_confidence"], ())
        self.assertEqual(dict(device_resident._Deferred([("a", 1)], b=2)), {"a": 1, "b": 2})

    def test_the_previous_recycles_device_leaves_are_released_when_the_next_call_starts(self):
        device_resident.enable(self.model)
        runner = self.model.RunModel(params=self.params)
        runner.apply.resident = True
        out = runner.apply(
            runner.params,
            None,
            {**self.feat, "prev": {"prev_pair": np.zeros((2, 2), np.float16), "prev_pos": np.zeros((2, 3))}},
        )
        prev = out.pop("prev")
        pending_before = sum(len(d._dev) for d in (out, dict.__getitem__(out, "distogram")))
        runner.apply(runner.params, None, {**self.feat, "prev": prev})
        pending_after = sum(len(d._dev) for d in (out, dict.__getitem__(out, "distogram")))
        self.assertGreater(pending_before, 0)
        self.assertEqual(pending_after, 0)


if __name__ == "__main__":
    unittest.main()
