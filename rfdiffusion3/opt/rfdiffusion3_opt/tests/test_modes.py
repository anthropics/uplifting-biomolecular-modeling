"""Tests for the mode table and the `--mode` command-line option."""

import dataclasses
import sys
import types
import unittest
from unittest import mock

from .. import modes, registry, stack


class TestModeTable(unittest.TestCase):
    def test_modes_and_default(self):
        self.assertEqual(modes.MODES, ("exact", "fast", "off"))
        self.assertEqual(modes.DEFAULT_MODE, "fast")
        self.assertEqual((modes.TABLE.modes, modes.TABLE.default), (modes.MODES, "fast"))
        self.assertEqual(modes.VARIANTS, ("design",))
        self.assertEqual(set(modes.KIT_MODES), {"exact", "fast"})
        self.assertEqual([m.name for m in modes.KIT_MODES.values() if m.default], [modes.DEFAULT_MODE])

    def test_fast_row(self):
        km = modes.KIT_MODES["fast"]
        self.assertEqual(
            km.env,
            {
                "RFD3_HOIST": "1",
                "RFD3_FZT": "1",
                "RFD3_CUDAGRAPH": "1",
                "RFD3_INIT_CHUNK": "1",
                "RFD3_COMPILE": "1",
                "RFD3_TOKEN_SDPA": "1",
                "RFD3_GATHER_ATTN": "1",
            },
        )
        self.assertEqual((km.tier, km.default), ("tolerance", True))
        res = modes.resolve("fast")
        self.assertEqual(
            (res.mode, res.env, res.tier, res.default),
            (
                "fast",
                {
                    "RFD3_HOIST": "1",
                    "RFD3_FZT": "1",
                    "RFD3_CUDAGRAPH": "1",
                    "RFD3_INIT_CHUNK": "1",
                    "RFD3_COMPILE": "1",
                    "RFD3_TOKEN_SDPA": "1",
                    "RFD3_GATHER_ATTN": "1",
                },
                "tolerance",
                True,
            ),
        )
        self.assertEqual(
            modes.describe_env(res.env),
            "RFD3_HOIST=1,RFD3_FZT=1,RFD3_CUDAGRAPH=1,RFD3_INIT_CHUNK=1,RFD3_COMPILE=1,RFD3_TOKEN_SDPA=1,RFD3_GATHER_ATTN=1",
        )
        self.assertIn("before rfd3.model is imported", res.activation_point)

    def test_mode_argument_follows_the_core(self):
        self.assertEqual(modes.mode_of(None, None), "fast")
        self.assertEqual(modes.mode_of(None, ""), "fast")
        self.assertEqual(modes.mode_of("exact", None), "exact")
        self.assertEqual(modes.mode_of("fast", "exact"), "fast")
        self.assertEqual(modes.mode_of(None, " Off "), "off")
        with self.assertRaises(modes.ModeError):
            modes.mode_of("other", None)
        with self.assertRaises(modes.ModeError):
            modes.mode_of(None, "turbo")
        with self.assertRaises(modes.ModeError):
            modes.mode_of("turbo", "exact")

    def test_exact_row(self):
        km = modes.KIT_MODES["exact"]
        self.assertEqual(km.env, {"RFD3_HOIST": "1", "RFD3_FZT": "1", "RFD3_CUDAGRAPH": "1", "RFD3_INIT_CHUNK": "1"})
        self.assertEqual((km.tier, km.default), ("exact", False))
        self.assertEqual(
            [f.name for f in dataclasses.fields(modes.KitMode)], ["name", "env", "tier", "kit_class", "default", "doc"]
        )
        self.assertTrue(all("OPT_CORE_PF_ALLOW_CANDIDATE" not in m.env for m in modes.KIT_MODES.values()))
        self.assertIn("OPT_CORE_PF_ALLOW_CANDIDATE", stack.lever_names())
        self.assertEqual(km.kit_class, registry.manifest()["class"])
        res = modes.resolve("exact")
        self.assertEqual(res.env, {"RFD3_HOIST": "1", "RFD3_FZT": "1", "RFD3_CUDAGRAPH": "1", "RFD3_INIT_CHUNK": "1"})
        self.assertEqual(modes.describe_env(res.env), "RFD3_HOIST=1,RFD3_FZT=1,RFD3_CUDAGRAPH=1,RFD3_INIT_CHUNK=1")
        self.assertIn("before rfd3.model is imported", res.activation_point)
        self.assertEqual(set(res.env), {"RFD3_HOIST", "RFD3_FZT", "RFD3_CUDAGRAPH", "RFD3_INIT_CHUNK"})

    def test_off_row(self):
        res = modes.resolve("off")
        self.assertEqual(res.env, {})
        self.assertIsNone(res.tier)
        self.assertEqual(modes.describe_env(res.env), "none")

    def test_default_and_normalize(self):
        self.assertEqual(modes.resolve(None).mode, "fast")
        self.assertEqual(modes.resolve(" EXACT ").mode, "exact")
        self.assertEqual(modes.normalize(""), "fast")

    def test_words_that_are_not_modes_are_refused(self):
        for name in ("other", "turbo", " OTHER "):
            with self.assertRaises(ValueError) as cm:
                modes.resolve(name)
            self.assertIn("is not a mode (exact|fast|off)", str(cm.exception))
        with self.assertRaises(ValueError):
            modes.resolve("exact", variant="predict")

    def test_every_mode_switch_is_a_stock_forbidden_name(self):
        forbidden = set(stack.lever_names())
        for km in modes.KIT_MODES.values():
            for k in km.env:
                self.assertIn(k, forbidden)
        self.assertIn("RFDIFFUSION3_OPT", forbidden)

    def test_jit_cache_key_raises_never_silent_unknown(self):
        no_cuda_build = types.SimpleNamespace(__version__="2.13.0+cpu", version=types.SimpleNamespace(cuda=None))
        with mock.patch.dict(sys.modules, {"torch": no_cuda_build}):
            with self.assertRaises(RuntimeError) as cm:
                modes.jit_cache_key()
            self.assertIn("without CUDA support", str(cm.exception))

        def _raise_no_gpu(_idx):
            raise RuntimeError("no CUDA GPUs are available")

        no_gpu = types.SimpleNamespace(
            __version__="2.13.0+cu130",
            version=types.SimpleNamespace(cuda="13.0"),
            cuda=types.SimpleNamespace(get_device_capability=_raise_no_gpu),
        )
        with mock.patch.dict(sys.modules, {"torch": no_gpu}):
            with self.assertRaises(RuntimeError) as cm:
                modes.jit_cache_key()
            self.assertIn("no CUDA GPUs are available", str(cm.exception))

        # A None entry in sys.modules makes the import raise ImportError.
        with mock.patch.dict(sys.modules, {"torch": None}):
            with self.assertRaises(ImportError):
                modes.jit_cache_key()

        happy = types.SimpleNamespace(
            __version__="2.13.0+cu130",
            version=types.SimpleNamespace(cuda="13.0"),
            cuda=types.SimpleNamespace(get_device_capability=lambda _idx: (9, 0)),
        )
        with mock.patch.dict(sys.modules, {"torch": happy}):
            self.assertEqual(modes.jit_cache_key(), "torch2.13.0-cu130-sm90")

    def test_kit_parts_match_hoist_py(self):
        src = open(f"{registry.kit_home()}/patched/rfd3/model/hoist.py", encoding="utf-8").read().splitlines()
        parts = [l for l in src if l.startswith("PARTS = ")]
        self.assertEqual(len(parts), 1)
        self.assertNotIn("environ", parts[0])
        self.assertIn(", ".join('"%s"' % p for p in modes.KIT_PARTS), parts[0])
        self.assertEqual(",".join(modes.KIT_PARTS), "pll,downcast,valid,where,dedup")


class TestCommandLineModeList(unittest.TestCase):
    def _mode_action(self, parser):
        return next(a for a in parser._actions if a.dest == "mode")

    def _subparsers(self):
        import argparse
        from .. import cli

        ap = cli.build_parser()
        return ap, next(a for a in ap._actions if isinstance(a, argparse._SubParsersAction)).choices

    def test_mode_choices_are_the_table(self):
        ap, subs = self._subparsers()
        for verb in ("design", "check", "warm"):
            act = self._mode_action(subs[verb])
            self.assertEqual(tuple(act.choices), modes.MODES, verb)
            self.assertEqual(act.metavar, "|".join(modes.MODES), verb)
            self.assertIsNone(act.default, verb)

    def test_a_word_that_is_not_a_mode_is_refused_at_the_parser(self):
        import io

        ap, _ = self._subparsers()
        # Upstream design arguments never reach argparse, so no extra arguments are needed.
        lines = {"design": [], "check": [], "warm": []}
        for verb, rest in lines.items():
            for name in ("other",):
                err = io.StringIO()
                with mock.patch("sys.stderr", err), self.assertRaises(SystemExit) as cm:
                    ap.parse_args([verb, "--mode", name] + rest)
                self.assertEqual(cm.exception.code, 2, verb)
                self.assertIn(f"invalid choice: '{name}'", err.getvalue(), verb)
            err = io.StringIO()
            with mock.patch("sys.stderr", err), self.assertRaises(SystemExit) as cm:
                ap.parse_args([verb, "--mode", "turbo"] + rest)
            self.assertEqual(cm.exception.code, 2, verb)
            self.assertIn("invalid choice: 'turbo'", err.getvalue(), verb)
            self.assertEqual(ap.parse_args([verb, "--mode", "fast"] + rest).mode, "fast", verb)


if __name__ == "__main__":
    unittest.main()
