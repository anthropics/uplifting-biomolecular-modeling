"""Tests for `xte`, the fused trunk Transition used in `exact` mode."""

import ast, os, re, unittest

from esmfold2_opt import modes, registry, report

HERE = os.path.dirname(os.path.abspath(__file__))
KIT_OPT = os.path.normpath(os.path.join(HERE, "..", ".."))
DRIVER = os.path.join(KIT_OPT, "forward", "fast_inference", "driver")


def _server_table():
    src = open(os.path.join(DRIVER, "ef2_server.py")).read()
    return ast.literal_eval(
        next(
            n.value
            for n in ast.parse(src).body
            if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "MODES" for t in n.targets)
        )
    )


def _pair_of(table, server_mode):
    groups = dict(g.split(":", 1) if ":" in g else (g, "") for g in table[server_mode][3].split(";"))
    return groups.get("pair", "").split(",")


class TestXte(unittest.TestCase):
    def test_registry_row(self):
        lv = registry.LEVERS["xte"]
        self.assertEqual(
            (lv.field, lv.kit_file, lv.tier_vs_kit_line, lv.probe),
            (registry.FIELD_PAIR, "ef2_xte.py", "bitwise", ("xte", "xte")),
        )
        self.assertEqual(tuple(lv.variants), tuple(registry.ALL_VARIANTS))
        self.assertEqual(registry.STRATEGY["xte"], "LOCAL.fused_transition")
        self.assertIsNone(lv.classes)

    def test_exact_set_carries_it_fast_set_does_not(self):
        table = _server_table()
        self.assertIn("xte", _pair_of(table, modes.KIT_MODES["exact"].server_mode))
        fast_pair = _pair_of(table, modes.KIT_MODES["fast"].server_mode)
        self.assertNotIn("xte", fast_pair)
        self.assertTrue({"t16", "t15"} & set(fast_pair))

    def test_configure_refuses_xte_beside_t16_by_name_and_installs_after_pair_v2(self):
        src = open(os.path.join(DRIVER, "ef2_server.py")).read()
        self.assertIn('"xte" in pair_flags and ("t16" in pair_flags or "t15" in pair_flags)', src)
        self.assertIn('XTE_LEVERS = ("xte",)', src)
        # `ef2_xte` is installed after `ef2_pair_v2`.
        self.assertLess(src.index("ef2_pair_v2.install(model, trunk="), src.index("ef2_xte.install(model)"))

    def test_shim_words_guard_and_fallthrough(self):
        src = open(os.path.join(DRIVER, "ef2_xte.py")).read()
        tree = ast.parse(src)
        consts = {
            t.id: ast.literal_eval(n.value)
            for n in tree.body
            if isinstance(n, ast.Assign)
            for t in n.targets
            if getattr(t, "id", None) in ("UPSTREAM_SOURCES", "LEVERS", "XTE_C", "FUSED_EPS")
        }
        self.assertEqual(consts["LEVERS"], ("xte",))
        self.assertNotIn("XTE_ROWS", src)
        self.assertNotIn("XTE_WORDS", src)
        self.assertEqual(
            consts["UPSTREAM_SOURCES"],
            (("transformers.models.esmfold2.modeling_esmfold2_common", "Transition.forward"),),
        )
        srcguard = open(os.path.join(DRIVER, "ef2_srcguard.py")).read()
        self.assertIn(
            "('transformers.models.esmfold2.modeling_esmfold2_common', 'Transition.forward'):",
            ast.unparse(ast.parse(srcguard)),
        )
        fwd = ast.get_source_segment(
            src, next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_xte_forward")
        )
        for token in (
            "xte_fallthrough",
            "C.Transition.forward(self, x)",
            'P.serve(self, x, residual=True, kind="xte")',
            "self._can_use_fused_path(x)",
            "if y is None:",
        ):
            self.assertIn(token, fwd)
        inst = ast.get_source_segment(
            src, next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "install")
        )
        for token in (
            'ef2_srcguard.check("xte", keys=UPSTREAM_SOURCES)',
            "eligible_modules(model)",
            "no_eligible_module",
            "P._pack(m)",
        ):
            self.assertIn(token, inst)
        names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
        self.assertTrue({"install", "uninstall", "levers_on", "refusal", "stats", "evidence", "describe"} <= names)

    def test_stack_and_report_rows(self):
        stack_src = open(os.path.join(os.path.dirname(HERE), "stack.py")).read()
        self.assertIn('("xte", "ef2_xte", lambda m: m.levers_on())', stack_src)
        self.assertIn('sys.modules["ef2_xte"].refusal()', stack_src)
        self.assertEqual(tuple(report.LEVERFOLD_KEYS["ef2_xte"]), ("xte_calls", "xte_fallthrough"))
        self.assertIn("ef2_xte", report.LEVER_MODULES_V2)
        rep_src = open(os.path.join(os.path.dirname(HERE), "report.py")).read()
        self.assertIn('elif name == "xte":', rep_src)

    def test_core_pin_floor_reaches_the_row(self):
        txt = open(os.path.join(KIT_OPT, "pyproject.toml")).read()
        v = re.search(r'\[tool\.opt_core\][^\[]*?version = "([0-9.]+)"', txt, re.S).group(1)
        self.assertGreaterEqual(tuple(int(p) for p in v.split(".")), (0, 5, 114, 0))


if __name__ == "__main__":
    unittest.main()
