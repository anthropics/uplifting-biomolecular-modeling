"""Tests for attention backend detection, `ESMFOLD2_OPT_REQUIRE_FAST_ENV` and image package pins."""

import contextlib
import importlib.util
import json
import os
import sys
import types
import unittest
from unittest import mock

from esmfold2_opt import attn, report, stack, stock_fold

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
PINS = json.load(open(os.path.join(TREE, "stock", "PINS.json")))
FAST = {
    "atom_attn": "flash_attn",
    "esmc_mlp": "te",
    "esmc_attn": "sdpa(chain_mask)",
    "esmc_rope": "flash_attn_triton",
    "versions": {"flash_attn": "2.8.3.post1", "transformer_engine": "2.6.0", "xformers": "0.0.33"},
}
SLOW = {
    "atom_attn": "sdpa",
    "esmc_mlp": "torch",
    "esmc_attn": "sdpa(chain_mask)",
    "esmc_rope": "torch",
    "versions": {},
    "import_errors": {"flash_attn": "ModuleNotFoundError: No module named 'flash_attn'"},
}


def fake_common(flag: bool):
    m = types.ModuleType(attn.COMMON_MODULE)
    m.FLASH_ATTN_AVAILABLE = flag
    return m


def fake_esmc(te: bool, rope: bool, xf: bool = False, fa: bool = False):
    m = types.ModuleType(attn.ESMC_MODULE)
    m._te_available, m._flash_attn_rotary_available, m._xformers_available, m._flash_attn_available = te, rope, xf, fa
    return m


def bare_box():
    """Hide upstream modules and accelerated packages so tests don't depend on installed packages."""
    stack_ctx = contextlib.ExitStack()
    stack_ctx.enter_context(mock.patch.dict(sys.modules, {attn.COMMON_MODULE: None, attn.ESMC_MODULE: None}))
    stack_ctx.enter_context(mock.patch.object(attn, "versions", lambda: {}))
    stack_ctx.enter_context(
        mock.patch.object(
            attn, "import_error", lambda mod: f"ModuleNotFoundError: No module named '{mod.split('.')[0]}'"
        )
    )
    return stack_ctx


class SWA3DRoPEAttention:  # Same name as the upstream class, since detection matches on class name.
    def forward(self, x, attention_params):
        return x


def _swa_forward_cached(self, x, attention_params):  # Named like the cached forward that `fast` mode installs.
    return x


def _forward_banded(self, x, attention_params):
    return x


def _something_else(self, x, attention_params):
    return x


LayerNormMLP = type("LayerNormMLP", (), {"__module__": "transformer_engine.pytorch.module.layernorm_mlp"})
_PyTorchLayerNormMLP = type("_PyTorchLayerNormMLP", (), {})  # Pure-PyTorch fallback, classified by class name.
MultiHeadAttention = type("MultiHeadAttention", (), {})
_FlashMultiHeadAttention = type("_FlashMultiHeadAttention", (), {})


class FakeModel:
    def __init__(self, mods):
        self._mods = list(mods)

    def modules(self):
        yield self
        yield from self._mods


def atoms(n_stock=0, n_u1=0, n_other=0):
    out = [SWA3DRoPEAttention() for _ in range(n_stock)]
    for _ in range(n_u1):
        a = SWA3DRoPEAttention()
        a.forward = types.MethodType(_swa_forward_cached, a)
        out.append(a)
    for _ in range(n_other):
        a = SWA3DRoPEAttention()
        a.forward = types.MethodType(_something_else, a)
        out.append(a)
    return out


class ReaderTest(unittest.TestCase):
    def test_flag_state_reads_the_module_constant(self):
        self.assertEqual(attn.flag_state(fake_common(True))["available"], True)
        self.assertEqual(attn.flag_state(fake_common(False))["available"], False)
        with bare_box():
            self.assertIsNone(attn.flag_state()["available"])
        with self.assertRaises(AttributeError):
            attn.flag_state(types.ModuleType("no_flag"))

    def test_forward_resolution_words(self):
        a = atoms(2, 1, 1)
        b = SWA3DRoPEAttention()
        b.forward = types.MethodType(_forward_banded, b)
        res = attn.forward_resolution(a + [b], {_forward_banded: attn.BANDED_WORD})
        self.assertEqual(
            res, {"banded": 1, "instance:_something_else": 1, "instance:_swa_forward_cached": 1, "stock": 2}
        )

    def test_kernel_word(self):
        self.assertEqual(attn.kernel_word(True, {}), "flash_attn")
        self.assertEqual(attn.kernel_word(False, {}), "sdpa")
        self.assertEqual(attn.kernel_word(None, {}), "unread")
        self.assertEqual(attn.kernel_word(True, {"stock": 6, "instance:_swa_forward_cached": 3}), "flash_attn")
        self.assertEqual(attn.kernel_word(False, {"instance:_swa_forward_cached": 9}), "sdpa")
        self.assertEqual(attn.kernel_word(True, {"stock": 8, "banded": 1}), "mixed(flash_attnx8,sdpax1)")
        self.assertEqual(attn.kernel_word(True, {"instance:_something_else": 2}), "unknown(instance:_something_else)")

    def test_esmc_state_module_and_bound(self):
        st = attn.esmc_state(esmc=fake_esmc(te=True, rope=True, xf=True))
        self.assertEqual(
            (st["esmc_mlp"], st["esmc_attn"], st["esmc_rope"], st["esmc_source"]),
            ("te", "sdpa(chain_mask)", "flash_attn_triton", "module"),
        )
        st = attn.esmc_state(esmc=fake_esmc(te=False, rope=False))
        self.assertEqual((st["esmc_mlp"], st["esmc_rope"]), ("torch", "torch"))
        with bare_box():
            self.assertEqual(attn.esmc_state()["esmc_mlp"], "unread")
        m = FakeModel([LayerNormMLP(), LayerNormMLP(), MultiHeadAttention()])
        st = attn.esmc_state(m, esmc=fake_esmc(te=True, rope=True))
        self.assertEqual(
            (st["esmc_mlp"], st["esmc_attn"], st["esmc_source"], st["esmc_bound"]),
            ("te", "sdpa(chain_mask)", "bound", {"mlp": {"te": 2}, "attn": {"sdpa(chain_mask)": 1}}),
        )
        st = attn.esmc_state(FakeModel([LayerNormMLP(), _PyTorchLayerNormMLP()]), esmc=fake_esmc(te=True, rope=True))
        self.assertEqual(st["esmc_mlp"], "mixed(tex1,torchx1)")
        st = attn.esmc_state(
            FakeModel([_PyTorchLayerNormMLP(), _FlashMultiHeadAttention()]), esmc=fake_esmc(te=False, rope=False)
        )
        self.assertEqual((st["esmc_mlp"], st["esmc_attn"]), ("torch", "flash_attn_varlen"))

    def test_state_and_words_with_a_model(self):
        m = FakeModel(atoms(6, 3) + [LayerNormMLP(), MultiHeadAttention()])
        with mock.patch.dict(
            "sys.modules", {attn.ESMC_MODULE: fake_esmc(te=True, rope=True, xf=True)}
        ), mock.patch.object(attn, "versions", lambda: dict(FAST["versions"])), mock.patch.object(
            attn, "import_error", lambda mod: None
        ):
            st = attn.state(m, common=fake_common(True))
        self.assertEqual(
            (st["atom_attn"], st["atom_modules"], st["atom_forward"]),
            ("flash_attn", 9, {"instance:_swa_forward_cached": 3, "stock": 6}),
        )
        self.assertEqual(
            attn.words(st),
            "atom_attn=flash_attn atom_forward=instance:_swa_forward_cachedx3,stockx6 esmc_mlp=te "
            "esmc_attn=sdpa(chain_mask) esmc_rope=flash_attn_triton flash_attn=2.8.3.post1 "
            "transformer_engine=2.6.0 xformers=0.0.33",
        )
        self.assertEqual(
            attn.words(st, forward=False),
            "atom_attn=flash_attn esmc_mlp=te esmc_attn=sdpa(chain_mask) esmc_rope=flash_attn_triton "
            "flash_attn=2.8.3.post1 transformer_engine=2.6.0 xformers=0.0.33",
        )
        with bare_box():
            st = attn.state(FakeModel(atoms(9)), common=fake_common(False))
        self.assertEqual((st["atom_attn"], st["upstream_flag"]), ("sdpa", False))
        self.assertTrue(attn.words(st).endswith("flash_attn=absent transformer_engine=absent xformers=absent"))
        self.assertIn("flash_attn", st["import_errors"])

    def test_metadata_words(self):
        self.assertEqual(attn.metadata_words({}), "flash_attn=absent transformer_engine=absent xformers=absent")
        self.assertEqual(
            attn.metadata_words({"flash_attn": "2.8.3.post1"}),
            "flash_attn=2.8.3.post1 transformer_engine=absent xformers=absent",
        )


class LinesTest(unittest.TestCase):
    def test_settings_line_carries_the_words(self):
        state = {"kernel_backend": "'fused'", "chunk": "None", "opm_chunk": "None"}
        base = stock_fold.settings_line("shipped", [], state)
        self.assertNotIn("atom_attn", base)
        line = stock_fold.settings_line("shipped", [], state, dict(FAST, atom_forward={"stock": 9}))
        self.assertTrue(
            line.startswith(
                base + " atom_attn=flash_attn atom_forward=stockx9 esmc_mlp=te esmc_attn=sdpa(chain_mask) "
                "esmc_rope=flash_attn_triton flash_attn=2.8.3.post1"
            ),
            line,
        )

    def test_active_dry_run_and_applied_lines(self):
        rep = {
            "active": True,
            "mode": "fast",
            "variant": "fast",
            "server_line": "opt14_msa",
            "levers_applied": [],
            "levers_fallback": [],
            "applied": "deferred",
            "attn": dict(FAST, atom_forward={}),
        }
        self.assertIn(
            " applied=deferred atom_attn=flash_attn esmc_mlp=te esmc_attn=sdpa(chain_mask) "
            "esmc_rope=flash_attn_triton flash_attn=2.8.3.post1",
            report.activation_line(rep),
        )
        dry = dict(
            rep,
            active=False,
            dry_run=True,
            server_mode="opt14_msa",
            attn_metadata="flash_attn=absent transformer_engine=absent xformers=absent",
        )
        dry.pop("attn")
        self.assertIn(" flash_attn=absent transformer_engine=absent xformers=absent", report.activation_line(dry))
        rec = {
            "server_mode": "opt14_msa",
            "levers_applied": ["tg"],
            "levers_fallback": [],
            "levers_not_for_variant": [],
            "attn": dict(FAST, atom_forward={"instance:_swa_forward_cached": 9}),
        }
        self.assertIn(
            " atom_attn=flash_attn atom_forward=instance:_swa_forward_cachedx9 esmc_mlp=te ",
            report.applied_line({}, rec),
        )


class RequireTest(unittest.TestCase):
    def _enter(self, cm):  # Equivalent of unittest's enterContext for Python older than 3.11.
        cm.__enter__()
        self.addCleanup(cm.__exit__, None, None, None)

    IMG = {"python_packages": {"flash_attn": "2.8.3.post1", "transformer_engine": "2.6.0"}}

    def test_require_value(self):
        self.assertFalse(attn.require_value({}))
        self.assertFalse(attn.require_value({attn.ENV_REQUIRE: "0"}))
        self.assertFalse(attn.require_value({attn.ENV_REQUIRE: ""}))
        self.assertTrue(attn.require_value({attn.ENV_REQUIRE: "1"}))
        with self.assertRaisesRegex(ValueError, "ESMFOLD2_OPT_REQUIRE_FAST_ENV='yes' is invalid, expected 1"):
            attn.require_value({attn.ENV_REQUIRE: "yes"})

    def test_refusal_sentence(self):
        self.enterContext(bare_box()) if hasattr(self, "enterContext") else self._enter(bare_box())
        on = {attn.ENV_REQUIRE: "1"}
        self.assertIsNone(attn.require_refusal(SLOW, environ={}, image=self.IMG))
        self.assertIsNone(attn.require_refusal(FAST, environ=on, image=self.IMG))
        self.assertEqual(attn.failing_words(FAST), [])
        why = attn.require_refusal(SLOW, environ=on, image=self.IMG)
        self.assertTrue(
            why.startswith(
                "ESMFOLD2_OPT_REQUIRE_FAST_ENV=1 requires the accelerated code paths, but this interpreter has "
                "atom_attn=sdpa (expected flash_attn; import flash_attn: ModuleNotFoundError: No module named "
                "'flash_attn'), esmc_mlp=torch (expected te; import transformer_engine.pytorch: "
            ),
            why,
        )
        self.assertIn("esmc_rope=torch (expected flash_attn_triton; import flash_attn.ops.triton.rotary: ", why)
        self.assertIn(
            'and the accelerated packages (flash_attn 2.8.3.post1, transformer_engine 2.6.0, listed under "image" in '
            'stock/PINS.json) are not all active. Stopping with exit code 3 instead of using the slower code paths',
            why,
        )
        self.assertNotIn("esmc_attn", why)
        part = dict(FAST, esmc_mlp="torch")
        self.assertRegex(
            attn.require_refusal(part, environ=on, image=self.IMG),
            "has esmc_mlp=torch \\(expected te; import transformer_engine\\.pytorch: \\w+Error",
        )
        unread = attn.require_refusal({}, environ=on, image=self.IMG)
        for w in ("atom_attn=unread", "esmc_mlp=unread", "esmc_rope=unread"):
            self.assertIn(w, unread)

    def test_refusal_metadata_form(self):
        on = {attn.ENV_REQUIRE: "1"}
        self.assertIsNone(attn.require_refusal_metadata(environ={}, image=self.IMG, vers={}))
        self.assertIsNone(
            attn.require_refusal_metadata(
                environ=on, image=self.IMG, vers={"flash_attn": "2.8.3.post1", "transformer_engine": "2.6.0"}
            )
        )
        why = attn.require_refusal_metadata(environ=on, image=self.IMG, vers={"flash_attn": "2.8.3.post1"})
        self.assertTrue(
            why.startswith(
                "ESMFOLD2_OPT_REQUIRE_FAST_ENV=1 requires the accelerated code paths, but the installed packages do "
                "not include transformer_engine (flash_attn=2.8.3.post1 transformer_engine=absent xformers=absent). "
                "In this environment, the accelerated packages (flash_attn "
                '2.8.3.post1, transformer_engine 2.6.0, listed under "image" in stock/PINS.json) are not all active. '
                'Stopping with exit code 3'
            ),
            why,
        )

    def test_stack_attn_gate(self):
        self.enterContext(bare_box()) if hasattr(self, "enterContext") else self._enter(bare_box())
        base = {"dry_run": True}
        self.assertIsNone(stack.attn_gate(base, {"image": self.IMG}, environ={}))
        self.assertEqual(base["attn_metadata"], "flash_attn=absent transformer_engine=absent xformers=absent")
        why = stack.attn_gate({"dry_run": True}, {"image": self.IMG}, environ={attn.ENV_REQUIRE: "1"})
        self.assertIn("the installed packages do not include flash_attn, transformer_engine", why)
        self.assertIn('"image" in stock/PINS.json', why)
        self.assertIn("expected 1", stack.attn_gate({"dry_run": True}, {}, environ={attn.ENV_REQUIRE: "2"}))
        base = {}
        why = stack.attn_gate(base, {"image": self.IMG}, environ={attn.ENV_REQUIRE: "1"})
        self.assertIn("atom_attn=unread", why)
        self.assertEqual(base["attn"]["atom_attn"], "unread")
        self.assertIsNone(stack.attn_gate({}, {"image": self.IMG}, environ={}))

    def test_the_switch_is_declared_and_reaches_the_stock_subprocess(self):
        from esmfold2_opt import _autoload

        self.assertIn(attn.ENV_REQUIRE, _autoload.ENV_NAMES)
        self.assertTrue(attn.ENV_REQUIRE.startswith(stack.ENV_MODE + "_"))
        self.assertNotIn(attn.ENV_REQUIRE, stack.PACKAGE_ENV)
        self.assertFalse(
            any(
                (attn.ENV_REQUIRE.startswith(s) if s.endswith("_") else attn.ENV_REQUIRE == s)
                for s in stack.stock_env_absent(PINS)
            )
        )
        cfg = open(os.path.join(TREE, "configs", "h100.env")).read()
        self.assertRegex(cfg, r"(?m)^export ESMFOLD2_OPT_REQUIRE_FAST_ENV=\$\{ESMFOLD2_OPT_REQUIRE_FAST_ENV:-0\}")
        last = [l for l in cfg.splitlines() if l.startswith("export ")][-1]
        self.assertTrue(last.startswith("export ESMFOLD2_OPT_REQUIRE_FAST_ENV="))


class ImagePinsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location(
            "check_pins_under_test", os.path.join(TREE, "stock", "check_pins.py")
        )
        cls.cp = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.cp)

    def _with_versions(self, table):
        def version(name):
            key = name.replace("-", "_")
            if key in table:
                return table[key]
            raise self.cp.md.PackageNotFoundError(name)

        return mock.patch.object(self.cp.md, "version", version)

    def test_pins_image_block(self):
        img = PINS["image"]
        self.assertIsInstance(img["base"], str)
        self.assertNotIn("image", PINS["pinned_stack"])
        self.assertIsInstance(PINS["pinned_stack"]["tested_on"], str)
        self.assertIn("H100", PINS["pinned_stack"]["tested_on"])
        self.assertIn(PINS["pinned_stack"]["torch"], PINS["pinned_stack"]["tested_on"])
        self.assertEqual(img["python_packages"]["flash_attn"], PINS["pinned_stack"]["flash_attn"])
        for w in img["wheels"]:
            self.assertRegex(w["sha256"], r"^[0-9a-f]{64}$")
            self.assertTrue(w["name"].endswith(".whl"))
        self.assertTrue(any(w["name"].startswith("flash_attn-2.8.3.post1") for w in img["wheels"]))
        self.assertNotIn("flash_attn", PINS["system"]["optional_absent"])

    def test_absent_package_is_refused_by_name(self):
        img = {"python_packages": {"flash_attn": "2.8.3.post1", "transformer_engine": "2.6.0"}}
        with self._with_versions({}):
            bad, detail = self.cp.image_pins(img)
        self.assertEqual(len(bad), 2, bad)
        self.assertEqual(bad[0], 'flash_attn: expected 2.8.3.post1, got None (see "image" in stock/PINS.json)')
        self.assertEqual(bad[1], 'transformer_engine: expected 2.6.0, got None (see "image" in stock/PINS.json)')
        self.assertEqual(detail["flash_attn"], {"expected": "2.8.3.post1", "got": None, "pinned": False})

    def test_wrong_version_is_refused_and_the_pin_passes(self):
        img = PINS["image"]
        with self._with_versions(
            {"flash_attn": "2.7.4", **{k: v for k, v in img["python_packages"].items() if k != "flash_attn"}}
        ):
            bad, _ = self.cp.image_pins(img)
        self.assertEqual(len(bad), 1)
        self.assertIn(f"expected {img['python_packages']['flash_attn']}, got 2.7.4", bad[0])
        with self._with_versions(dict(img["python_packages"])):
            bad, detail = self.cp.image_pins(img)
        self.assertEqual(bad, [])
        self.assertTrue(all(d["pinned"] for d in detail.values()))
        self.assertEqual(self.cp.image_pins(None), ([], {}))

    def test_main_warns_naming_the_layer(self):
        import io, contextlib

        err = io.StringIO()
        with self._with_versions({}), mock.patch.object(self.cp, "check", lambda pins: ([], {})), mock.patch.object(
            self.cp.sys, "argv", ["check_pins.py", "--quiet"]
        ), contextlib.redirect_stderr(err):
            self.cp.main()
        self.assertIn(
            "check_pins: WARNING: optional packages are not as tested: flash_attn: expected "
            f"{PINS['image']['python_packages']['flash_attn']}, got None (see \"image\" in stock/PINS.json)",
            err.getvalue(),
        )

    def test_main_refuses_a_wrong_commit(self):
        import io

        err, source = io.StringIO(), json.dumps({"vcs_info": {"commit_id": "0" * 40}})
        installed = mock.Mock(version="1", read_text=lambda name: source)
        with mock.patch.object(self.cp.md, "distribution", lambda name: installed), contextlib.redirect_stderr(err):
            with self.assertRaises(SystemExit) as stopped:
                self.cp.main()
        self.assertEqual(stopped.exception.code, 3)
        self.assertIn(f"installed from commit {'0' * 40}, expected", err.getvalue())


class ActivationOrderTest(unittest.TestCase):
    """Check that allocator settings are exported before the run-time check imports upstream."""

    def test_metadata_form_imports_nothing(self):
        base = {"dry_run": False}
        with mock.patch.object(
            attn, "state", side_effect=AssertionError("attn.state must not run in the metadata form")
        ), mock.patch.object(attn, "flag_state", side_effect=AssertionError("no upstream import in the metadata form")):
            self.assertIsNone(stack.attn_gate(base, {"image": {}}, environ={}, metadata_only=True))
        self.assertIn("attn_metadata", base)
        self.assertNotIn("attn", base)

    def test_stack_gates_use_the_metadata_form(self):
        calls = []
        passing = lambda *a, **k: (True, {}, None)
        with mock.patch.object(
            stack, "attn_gate", lambda base, p, **k: calls.append(k) or "stop here (test)"
        ), mock.patch.object(stack, "version_gate", passing), mock.patch.object(
            stack, "pins_gate", passing
        ), mock.patch("esmfold2_opt._producers.refusal", lambda: None), mock.patch(
            "esmfold2_opt._core_gate.gate", lambda *a, **k: {"pinned": {}, "installed": {}}
        ):
            why = stack._stack_gates({"gpu": {}, "notes": [], "target_gpu": None}, {"image": {}})
        self.assertEqual(why, "stop here (test)")
        self.assertTrue(calls, "the stack gates call attn_gate")
        self.assertTrue(all(k.get("metadata_only") for k in calls), calls)

    def test_big_alloc_export_precedes_the_runtime_gate(self):
        order = []
        res = types.SimpleNamespace(
            n_gpu=2, notes=[], overrides={"EF2_TEST_OVERRIDE": "1"}, composition={"xl": True, "alloc_strict": True}
        )

        def runtime_gate(base, p, **k):
            order.append("metadata" if k.get("metadata_only") else "runtime")
            return None if k.get("metadata_only") else "stop here (test)"

        gates = lambda base, variant: (
            base.update(kit_home=os.path.join(TREE, "opt", "forward")),
            (None, {"image": {}}),
        )[1]
        with mock.patch.object(stack, "_gates", gates), mock.patch.object(
            stack, "register_instance_counter", lambda: {"n": 0, "method": "counted"}
        ), mock.patch.object(stack, "kit_levers_applied", lambda: []), mock.patch.object(
            stack, "resolve", lambda *a, **k: res
        ), mock.patch.object(
            stack._big, "alloc_export", lambda: order.append("alloc_export") or {"alloc": "test"}
        ), mock.patch.object(stack, "attn_gate", runtime_gate), mock.patch.dict(os.environ, {}, clear=False):
            rep = stack._activate_body("big", "fast", strict=False, trigger=None)
            self.assertNotIn("EF2_TEST_OVERRIDE", os.environ)
        self.assertEqual(order, ["alloc_export", "runtime"], order)
        self.assertFalse(rep.get("active"))
        self.assertEqual(rep.get("reason"), "stop here (test)")


if __name__ == "__main__":
    unittest.main()
