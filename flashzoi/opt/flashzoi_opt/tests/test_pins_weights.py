"""Tests for library version pins and weights checksums."""

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import shutil
import tempfile
import unittest

from flashzoi_opt import stack, weights
from flashzoi_opt.tests import _stubs


class TestPinsGate(unittest.TestCase):
    def test_schema(self):
        t = _stubs.Tree().enter()
        try:
            pins = stack.read_pins()
            for k in ("package", "stack", "weights", "config_json_sha256"):
                self.assertIn(k, pins)
            p = os.path.join(t.root, "stock", "PINS.json")
            bad = _stubs.pins_stub()
            del bad["stack"]["flash-attn"]
            json.dump(bad, open(p, "w"))
            with self.assertRaises(KeyError):
                stack.read_pins()
        finally:
            t.exit()

    def test_versions_public_vs_local(self):
        pins = _stubs.pins_stub()
        ok = dict(_stubs.PINNED)
        self.assertEqual(stack.pins_check(pins, ok), [])
        # A CPU wheel without the local version tag matches the pin.
        self.assertEqual(stack.pins_check(pins, dict(ok, torch="2.5.1")), [])
        bad = stack.pins_check(pins, dict(ok, torch="2.6.0+cu124", **{"flash-attn": None}))
        self.assertEqual(
            bad, ["torch 2.6.0+cu124 (tested with 2.5.1)", "flash-attn not installed (tested with 2.7.0.post2)"]
        )
        # pins_check ignores the borzoi-pytorch pin, which stock_pin_check checks.
        self.assertEqual(stack.pins_check(pins, dict(ok, **{"borzoi-pytorch": "0.5.0"})), [])
        self.assertEqual(
            stack.stock_pin_check(pins, dict(ok, **{"borzoi-pytorch": "0.5.0"})),
            ["borzoi-pytorch is 0.5.0, but 0.5.1 is required"],
        )
        self.assertEqual(stack.stock_pin_check(pins, dict(ok, torch="2.6.0")), [])
        self.assertEqual(stack.pins_check(pins, dict(ok, python="3.12.1")), ["python 3.12 (tested with 3.11)"])

    def test_installed_versions_shape(self):
        v = stack.installed_versions()
        for k in ("borzoi-pytorch", "torch", "triton", "flash-attn", "transformers", "python"):
            self.assertIn(k, v)


class TestWeightsPins(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.files = {}
        for name, data in (("model.safetensors", b"abcd"), ("config.json", b"{}")):
            p = os.path.join(self.d, name)
            open(p, "wb").write(data)
            self.files[name] = p
        self._resolve = weights.resolve_file
        weights.resolve_file = lambda repo, filename, revision: self.files[filename]

    def tearDown(self):
        weights.resolve_file = self._resolve
        shutil.rmtree(self.d, ignore_errors=True)

    def _pins(self, **over):
        w = {"revision": "0" * 40, "model.safetensors_sha256": hashlib.sha256(b"abcd").hexdigest(), "bytes": 4}
        w.update(over)
        return {"weights": {"johahi/flashzoi-replicate-0": w}, "config_json_sha256": hashlib.sha256(b"{}").hexdigest()}

    def test_pinned_digest_says_pinned(self):
        rec = weights.assert_pins(self._pins(), "johahi/flashzoi-replicate-0")
        self.assertEqual(rec["bytes"], 4)
        self.assertEqual(rec["model.safetensors_sha256"], hashlib.sha256(b"abcd").hexdigest())
        self.assertIn("config.json_sha256", rec)
        self.assertEqual((rec["word"], rec["differs"]), (weights.WEIGHTS_WORDS[0], []))
        self.assertEqual(
            weights.weights_words(rec),
            "loading johahi/flashzoi-replicate-0@000000000000 (checksum "
            f"{hashlib.sha256(b'abcd').hexdigest()[:12]} OK)",
        )
        err = io.StringIO()
        line = weights.say_weights(rec, stream=err)
        self.assertEqual(err.getvalue(), line + "\n")
        self.assertTrue(line.startswith("[flashzoi-opt] loading johahi/flashzoi-replicate-0@"))

    def test_unknown_digests_say_not_pinned_and_load(self):
        sha12 = hashlib.sha256(b"abcd").hexdigest()[:12]
        # Mismatched weights still load without raising.
        rec = weights.assert_pins(self._pins(**{"model.safetensors_sha256": "0" * 64}), "johahi/flashzoi-replicate-0")
        self.assertEqual(rec["word"], weights.WEIGHTS_WORDS[1])
        self.assertEqual(len(rec["differs"]), 1)
        self.assertIn("sha256", rec["differs"][0])
        self.assertEqual(rec["pinned_sha256"], "0" * 64)
        self.assertEqual(rec["model.safetensors_sha256"][:12], sha12)
        line = weights.weights_words(rec)
        self.assertTrue(
            line.startswith(
                f"WARNING: checkpoint {sha12} differs from the original weights, which are the ones that were tested "
                "(johahi/flashzoi-replicate-0@"
            ),
            line,
        )
        self.assertTrue(weights.WEIGHTS_NOTICE.startswith("differs from the original weights"))
        self.assertIn(weights.WEIGHTS_NOTICE, line)
        err = io.StringIO()
        self.assertEqual(weights.say_weights(rec, stream=err), err.getvalue().rstrip("\n"))
        self.assertIn(f"[flashzoi-opt] WARNING: checkpoint {sha12} differs from the original weights", err.getvalue())
        rec = weights.assert_pins(self._pins(bytes=5), "johahi/flashzoi-replicate-0")
        self.assertEqual(rec["word"], weights.WEIGHTS_WORDS[1])
        self.assertIn("bytes", rec["differs"][0])
        pins = self._pins()
        pins["config_json_sha256"] = "1" * 64
        rec = weights.assert_pins(pins, "johahi/flashzoi-replicate-0")
        self.assertEqual(rec["word"], weights.WEIGHTS_WORDS[1])
        self.assertIn("config.json", rec["differs"][0])

    def test_missing_pin_and_missing_file_refuse_by_name(self):
        with self.assertRaises(weights.WeightsError) as cm:
            weights.assert_pins({"weights": {}}, "johahi/flashzoi-replicate-0")
        self.assertIn("missing the revision or checksum for johahi/flashzoi-replicate-0", str(cm.exception))

        def gone(repo, filename, revision):
            raise weights.WeightsError(f"{repo}@{revision[:12]} {filename} was not found in the Hugging Face cache")

        weights.resolve_file = gone
        with self.assertRaises(weights.WeightsError) as cm:
            weights.assert_pins(self._pins(), "johahi/flashzoi-replicate-0")
        self.assertIn("model.safetensors was not found in the Hugging Face cache", str(cm.exception))

    def test_stock_caller_words_its_replicates_the_same_way(self):
        script = os.path.join(stack.opt_home(), "flashzoi_opt", "stock_pred.py")
        spec = importlib.util.spec_from_file_location("stock_pred_script_weights", script)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.resolve_cached = lambda repo, filename, revision: self.files[filename]
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rec = mod.assert_pins(self._pins(), "johahi/flashzoi-replicate-0")
            bad = mod.assert_pins(self._pins(**{"model.safetensors_sha256": "0" * 64}), "johahi/flashzoi-replicate-0")
        self.assertEqual((rec["word"], bad["word"]), mod.WEIGHTS_WORDS)
        self.assertEqual(mod.WEIGHTS_WORDS, weights.WEIGHTS_WORDS)
        self.assertEqual(mod.WEIGHTS_NOTICE, weights.WEIGHTS_NOTICE)
        lines = err.getvalue().splitlines()
        self.assertEqual(len(lines), 2, lines)
        self.assertTrue(
            lines[0].startswith("[flashzoi original] loading johahi/flashzoi-replicate-0@000000000000 (checksum ")
            and lines[0].endswith(" OK)"),
            lines[0],
        )
        self.assertTrue(
            lines[1].startswith(
                f"[flashzoi original] WARNING: checkpoint {hashlib.sha256(b'abcd').hexdigest()[:12]} differs "
                "from the original weights"
            ),
            lines[1],
        )
        with self.assertRaises(RuntimeError):
            mod.assert_pins({"weights": {}}, "johahi/flashzoi-replicate-0")  # A missing pin still raises.

    @unittest.skipUnless(
        importlib.util.find_spec("huggingface_hub"),
        "huggingface_hub not installed: weights.resolve_file's offline miss is its refusal",
    )
    def test_offline_miss_refuses(self):
        weights.resolve_file = self._resolve
        saved = {k: os.environ.get(k) for k in ("HF_HOME", "HF_HUB_OFFLINE")}
        os.environ["HF_HOME"] = self.d
        os.environ["HF_HUB_OFFLINE"] = "1"
        try:
            with self.assertRaises(weights.WeightsError) as cm:
                weights.assert_pins(self._pins(), "johahi/flashzoi-replicate-0")
            self.assertIn("not found in the Hugging Face cache", str(cm.exception))
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


if __name__ == "__main__":
    unittest.main()
