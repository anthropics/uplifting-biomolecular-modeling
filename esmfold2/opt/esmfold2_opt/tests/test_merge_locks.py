"""Check that shared definitions, such as the mode table and settings, exist in one place."""

import os
import re
import unittest

from esmfold2_opt import _autoload, cli, det, modes, report, settings, stack

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OPT = os.path.dirname(PKG)
TREE = os.path.dirname(OPT)


def _modules():
    return {
        f: open(os.path.join(PKG, f), encoding="utf-8").read() for f in sorted(os.listdir(PKG)) if f.endswith(".py")
    }


def _tree_present():
    return os.path.isfile(os.path.join(TREE, "run.sh")) and os.path.isdir(os.path.join(TREE, "stock"))


TABLE_PENDING: tuple = ()  # Modes that _autoload declares before modes.MODES has them.


class TestLeverfoldKeysAreRealCounters(unittest.TestCase):
    def test_every_leverfold_key_is_a_counter_its_module_writes(self):
        """Check that each report.LEVERFOLD_KEYS entry names a counter its module writes."""
        here = os.path.dirname(os.path.abspath(__file__))
        drv = os.path.join(os.path.dirname(os.path.dirname(here)), "forward", "fast_inference", "driver")
        if not os.path.isdir(drv):
            self.skipTest("kit checkout not found")
        for mod, keys in report.LEVERFOLD_KEYS.items():
            src = open(os.path.join(drv, mod + ".py")).read()
            for k in keys:
                if mod == "ef2_opt" and k.startswith("graph_budget_eager_"):
                    self.assertIn('STATS["graph_budget_eager_" + where]', src)
                    continue
                if mod == "ef2_opt" and k.startswith("sampler_graph_clears_"):
                    self.assertIn('STATS["sampler_graph_clears_" + reason]', src)
                    continue
                self.assertTrue(f'STATS["{k}"]' in src or f'"{k}"' in src, f"{mod}.{k} is not a counter of {mod}.py")


class TestOneTableEach(unittest.TestCase):
    def test_one_mode_table(self):
        src = _modules()
        for f, s in src.items():
            if f == "modes.py":
                continue
            for name in ("opt14_msa", "opt7x"):
                self.assertNotRegex(
                    s, rf'["\']{name}["\']', f"{f} names the server mode {name}: modes.KIT_MODES is the one table"
                )
        self.assertEqual(tuple(modes.MODES), ("exact", "fast", "big", "off"))
        self.assertEqual(modes.DEFAULT_MODE, "fast")
        run_sh = open(os.path.join(TREE, "run.sh"), encoding="utf-8").read()
        self.assertNotRegex(run_sh, r"package default \((exact|fast|off)\)", "run.sh carries a second default literal")
        self.assertEqual(set(modes.KIT_MODES), {"exact", "fast", "big"})
        self.assertEqual(modes.KIT_MODES["big"].server_mode, "opt14_msa")
        self.assertTrue(modes.KIT_MODES["big"].xl)
        self.assertEqual({n for n, km in modes.KIT_MODES.items() if km.xl}, {"fast", "big"})
        self.assertEqual([n for n, km in modes.KIT_MODES.items() if km.alloc_strict], ["big"])
        self.assertEqual(set(modes.KIT_LINES["big"]), {"fast"})
        self.assertEqual(
            set(_autoload.MODES),
            set(modes.MODES) | set(TABLE_PENDING),
            "the import-free copy in _autoload.py drifted from modes.MODES",
        )
        self.assertFalse(
            set(TABLE_PENDING) & set(modes.MODES), "a pending mode reached modes.MODES: retire it from TABLE_PENDING"
        )
        self.assertFalse(hasattr(modes, "RETIRED_MODES"))
        self.assertFalse(hasattr(_autoload, "RETIRED_MODES"))
        self.assertEqual(
            _autoload.EXIT_NOT_ACTIVE,
            report.EXIT_NOT_ACTIVE,
            "the import-free copy in _autoload.py drifted from report.EXIT_NOT_ACTIVE",
        )
        self.assertEqual(_autoload.TAG, report.TAG, "the import-free copy in _autoload.py drifted from report.TAG")

    def test_autoload_declares_every_switch_name(self):
        from esmfold2_opt import attn, ablation

        declared = {
            stack.ENV_MODE, stack.ENV_FORCE, stack.ENV_HOME, stack.ENV_KIT, stack.ENV_WEIGHTS_MEMO_DIR,
            report.ENV_CACHE_SCOPE, attn.ENV_REQUIRE, ablation.ENV_ABLATE,
        }
        self.assertEqual(set(_autoload.ENV_NAMES), declared)
        src = _modules()
        used = {m for s in src.values() for m in re.findall(r"ESMFOLD2_OPT(?:_[A-Z][A-Z_]*[A-Z])?(?![A-Z_])", s)}
        self.assertEqual(
            used - set(_autoload.ENV_NAMES),
            set(),
            "an ESMFOLD2_OPT* name in package code that _autoload does not declare",
        )

    def test_the_pin_names_the_imported_core_and_the_gate_is_statement_one_of_every_entry(self):
        from opt_core.gates import core_pin, imported_core
        from esmfold2_opt._core_gate import gate, version_tuple

        pin = core_pin(os.path.join(OPT, "pyproject.toml"))
        core = imported_core()
        # The pin is a minimum version.
        self.assertLessEqual(version_tuple(pin["version"]), version_tuple(core["version"]))
        facts = gate(os.path.join(PKG, "cli.py"))
        self.assertEqual(facts["pinned"]["version"], pin["version"])
        self.assertEqual(facts["installed"]["package_dir"], core["package_dir"])
        cli_src = open(os.path.join(PKG, "cli.py"), encoding="utf-8").read()
        body = cli_src.split("def main(", 1)[1].split("\n", 1)[1]
        self.assertTrue(
            body.lstrip().startswith("core_gate(kit_anchor(__file__))"), "cli.main's first statement is the core gate"
        )
        auto = open(os.path.join(PKG, "_autoload.py"), encoding="utf-8").read()
        self.assertLess(
            auto.find("\n    _core_gate(_kit_anchor(__file__))"),
            auto.find("\n        from opt_core.autoload import install"),
            "the .pth hook gates before its module-level opt_core import",
        )
        self.assertGreater(auto.find("\n    _core_gate(_kit_anchor(__file__))"), 0)
        stack_src = open(os.path.join(PKG, "stack.py"), encoding="utf-8").read()
        self.assertIn("core_gate(os.path.join(opt_home(), \"pyproject.toml\")", stack_src)
        self.assertNotRegex(stack_src, r"core_pin_check\(")

    def test_stock_child_modules_hold_no_core_beyond_the_proof_machinery(self):
        src = _modules()
        for f in (
            "stock_fold.py", "modes.py", "report.py", "settings.py", "det.py", "inputs.py",
            "outputs.py", "_autoload.py",
        ):
            for line in src[f].splitlines():
                if re.match(r"(from opt_core|import opt_core)", line):
                    self.fail(f"{f}: opt_core imported at module level: {line.strip()}")

    def test_one_settings_resolver(self):
        src = _modules()
        self.assertIn("settings.resolve(", src["cli.py"])
        self.assertNotIn("seeds", settings.STOCK_FLAGS)

    def test_stock_route_adds_nothing_beyond_the_settings(self):
        src = _modules()
        for f, s in src.items():
            if f == "det.py":
                continue
            self.assertNotRegex(
                s, r"torch\.backends\.\w+(\.\w+)*\s*=", msg=f"{f} writes a torch backend flag outside det.py"
            )
            self.assertNotRegex(
                s,
                r"use_deterministic_algorithms\(|set_float32_matmul_precision\(",
                msg=f"{f} sets a torch switch outside det.py",
            )
        calls = re.findall(r"model\.set_\w+\(", src["stock_fold.py"])
        self.assertEqual(
            sorted(set(calls)), [], msg="stock_fold.py names a model setter directly; model_calls() is the only path"
        )

    def test_one_variant_table(self):
        src = _modules()
        self.assertEqual(tuple(modes.VARIANTS), ("fast", "full_msa", "full_nomsa"))
        for table in (modes.SERVER_VARIANT, modes.VARIANT_USES_MSA):
            self.assertEqual(set(table), set(modes.VARIANTS))

    def test_one_deterministic_recipe(self):
        src = _modules()
        for f, s in src.items():
            if f == "det.py":
                continue
            self.assertNotIn(":4096:8", s, f"{f} spells the CUBLAS workspace literal: det.py is the one place")
            self.assertNotRegex(
                s, r"(?m)^(DET_ENV|DET_FOLD_KWARGS)\s*=", msg=f"{f} carries a second deterministic recipe"
            )
        self.assertIn("CUBLAS_WORKSPACE_CONFIG", det.ENV)

    def test_verbs(self):
        self.assertEqual(set(cli.COMMANDS), {"pred", "check", "warm"})

    def test_no_measurement_side_file(self):
        src = _modules()
        self.assertNotIn("manifest.py", src)
        for f, s in src.items():
            for word in ("opt_manifest.json", "stock_env_proof.json", "lever_report", "MANIFEST_SCHEMA"):
                self.assertNotIn(word, s, msg=f"{f} names {word}")


@unittest.skipUnless(
    _tree_present(), "release tree not present around the package (installed copy): tree locks skipped"
)
class TestOneFileEach(unittest.TestCase):
    def test_one_stock_caller(self):
        self.assertTrue(os.path.isfile(os.path.join(PKG, "stock_fold.py")))
        self.assertFalse(
            os.path.exists(os.path.join(TREE, "stock", "stock_fold.py")), "a second stock caller exists under stock/"
        )
        run_sh = open(os.path.join(TREE, "run.sh"), encoding="utf-8").read()
        self.assertNotIn("stock/stock_fold.py", run_sh)

    def test_one_kit_class_one_kit(self):
        self.assertTrue(os.path.isdir(os.path.join(TREE, "opt/forward/fast_inference")))
        self.assertEqual(sorted(os.listdir(os.path.join(TREE, "opt/forward"))), ["fast_inference", "large_inputs"])

    def test_run_sh_commands_match_the_cli(self):
        run_sh = open(os.path.join(TREE, "run.sh"), encoding="utf-8").read()
        m = re.search(r'case "\$CMD" in ([a-z|]+)\)', run_sh)
        self.assertIsNotNone(m, "run.sh's command case line not found")
        self.assertEqual(set(m.group(1).split("|")), set(cli.COMMANDS))
        self.assertNotRegex(run_sh, r"run\.sh fold\b", msg="the command is pred, not fold")
        self.assertIn("python -m esmfold2_opt", run_sh)

    def test_one_variants_literal_and_run_sh_in_step(self):
        from esmfold2_opt import modes, registry

        self.assertIs(modes.VARIANTS, registry.ALL_VARIANTS)
        run_sh = open(os.path.join(TREE, "run.sh"), encoding="utf-8").read()
        self.assertRegex(run_sh, "--variant V +Model: " + " .*".join(name + ",?" for name in registry.ALL_VARIANTS))
        literal = re.compile(r'\(\s*"fast"\s*,\s*"full_msa"\s*,\s*"full_nomsa"\s*\)')
        hits = [
            f
            for f in os.listdir(PKG)
            if f.endswith(".py") and literal.search(open(os.path.join(PKG, f), encoding="utf-8").read())
        ]
        self.assertEqual(hits, ["registry.py"], f"the variants tuple is written in more than one place: {hits}")

    def test_pins_carry_no_settings_block(self):
        pins = stack.pins()
        self.assertNotIn(
            "settings",
            pins,
            "stock/PINS.json carries a settings block: the library's own defaults (library_defaults) are "
            "the only settings record",
        )


if __name__ == "__main__":
    unittest.main()
