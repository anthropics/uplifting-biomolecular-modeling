"""Check that the kit modes map to entries in the kit server's MODES table."""

import ast
import os
import re
import unittest

from esmfold2_opt import modes, registry, stack
from esmfold2_opt.tests import _stubs


class TestModesMatchServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kit = _stubs.require_kit()
        cls.server = os.path.join(cls.kit, modes.SERVER_RELPATH)
        cls.table = modes.server_table(cls.server)
        cls.src = open(cls.server, encoding="utf-8").read()

    def test_every_kit_mode_names_a_server_mode(self):
        self.assertEqual(set(self.table), {km.server_mode for km in modes.KIT_MODES.values()})
        for name, km in modes.KIT_MODES.items():
            self.assertIn(km.server_mode, self.table, f"{name} -> {km.server_mode} is not in the server table")
        for m in modes.MODES:
            self.assertTrue(m == "off" or m in modes.KIT_MODES)

    def test_fast_is_the_package_default(self):
        self.assertEqual(modes.DEFAULT_MODE, "fast")
        self.assertEqual(modes.KIT_MODES["fast"].server_mode, "opt14_msa")
        self.assertEqual(modes.KIT_MODES["fast"].overrides, {})

    def test_exact_is_the_kit_opt7x_definition(self):
        """Check that `exact` resolves to the kit's `opt7x` entry on every variant."""
        m = re.search(r"['\"]opt7x['\"]\s*:\s*(\([^()]*\))", self.src)
        self.assertIsNotNone(m, "the kit server no longer defines opt7x")
        literal = m.group(1)
        self.assertEqual(modes.KIT_MODES["exact"].server_mode, "opt7x")
        self.assertEqual(modes.KIT_MODES["exact"].overrides, {})
        for v in modes.VARIANTS:
            res = modes.resolve("exact", v, self.kit)
            self.assertEqual(res.server_mode, "opt7x")
            self.assertEqual(res.entry, ast.literal_eval(literal))
            self.assertEqual(repr(res.entry), literal)
            self.assertEqual(modes.describe_line(res), "opt7x")
            self.assertEqual(
                len(res.entry),
                4,
                "opt7x carries its own W4 field and its own group field: EF2_W4 / EF2_MK / "
                "EF2_MSA are never read for it",
            )
            groups = modes.parse_extra(res.entry[3])
            self.assertNotIn("mk", groups)
            self.assertNotIn("msa", groups)
            self.assertEqual(
                res.levers,
                ["fused"]
                + res.entry[2].split(",")
                + groups["atom"]
                + ["fz"]
                + res.entry[1].split("+")
                + groups["msa2"]
                + groups["pair"]
                + groups["hoist"]
                + groups["ln"]
                + groups["dit"],
            )
            self.assertEqual(
                res.levers_for_variant + res.levers_not_for_variant
                if False
                else sorted(res.levers_for_variant + res.levers_not_for_variant),
                sorted(res.levers),
            )
            self.assertEqual(
                res.levers_not_for_variant, [n for n in res.levers if not registry.acts_on(registry.LEVERS[n], v)]
            )
            self.assertEqual(
                set(res.levers_not_for_variant),
                {"fast": {"mh", "trimul", "glue", "xtr"}, "full_msa": {"rg"}, "full_nomsa": {"rg", "mh"}}[v],
            )

    def test_resolution_reads_the_table(self):
        for mode in modes.KIT_MODES:
            if modes.KIT_MODES[mode].blocked:
                continue
            for v in modes.VARIANTS:
                res = modes.resolve(mode, v, self.kit)
                self.assertEqual(res.entry, self.table[res.server_mode])
                self.assertEqual(res.composition["base"], "fused")
                self.assertFalse(
                    res.levers_unknown, f"{mode}/{v}: flags the registry does not describe: {res.levers_unknown}"
                )
                for n in res.levers_for_variant + res.levers_not_for_variant:
                    self.assertIn(n, registry.LEVERS)
                if v == "fast":
                    self.assertTrue(
                        set(res.levers_not_for_variant)
                        >= {
                            n
                            for n in res.levers
                            if n in registry.LEVERS and registry.LEVERS[n].variants == registry.FULL_MODEL
                        }
                    )
                    self.assertNotIn("rg", res.levers_not_for_variant)
                else:
                    self.assertEqual(
                        set(res.levers_not_for_variant),
                        {n for n in res.levers if not registry.acts_on(registry.LEVERS[n], v)},
                    )
                    self.assertTrue(set(res.levers_not_for_variant) <= {"rg", "mh"})

    def test_exact_never_sets_the_override_switches(self):
        for v in modes.VARIANTS:
            res = modes.resolve("exact", v, self.kit)
            self.assertEqual(res.overrides, {})
            self.assertFalse(res.composition["mk"])
            self.assertEqual(res.composition["msa"], [])
            self.assertNotIn("mk", res.levers)
            self.assertNotIn("msa", res.levers)
            for n in res.levers:
                self.assertFalse(
                    registry.LEVERS[n].tier_vs_kit_line.startswith("T2"),
                    f"{n} is a tolerance-tier lever but sits in the exact line",
                )

    def test_configure_parsing_premises(self):
        """Check that the server parses mode tuples the same way as `composition()`."""
        body = self.src[self.src.index("def configure(") :]
        body = body[: body.index("\ndef ", 10)]
        pe = self.src[self.src.index("def parse_extra(") :]
        pe = pe[: pe.index("\ndef ", 10)]
        self.assertRegex(body, r"\.split\(['\"]\+['\"]\)")
        self.assertRegex(body, r"\.split\(['\"],['\"]\)")
        self.assertRegex(pe, r"\.split\(['\"];['\"]\)")
        self.assertIn('partition(":")', pe)
        self.assertIn('"mk"', body)
        self.assertIn('groups.get("msa"', body)
        srv_groups = ast.literal_eval(
            next(
                n.value
                for n in ast.parse(self.src).body
                if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "GROUPS" for t in n.targets)
            )
        )
        self.assertEqual(tuple(srv_groups), modes.GROUPS)
        for g in modes.GROUPS:
            self.assertIn(g, modes.GROUP_INSTALL_ORDER)

    def test_server_reads_the_override_switches_for_any_mode(self):
        body = self.src[self.src.index("def configure(") :]
        body = body[: body.index("\ndef ", 10)]
        self.assertRegex(body, r'os\.environ\.get\("EF2_MK"')
        self.assertRegex(body, r'os\.environ\.get\("EF2_MSA"')
        self.assertRegex(body, r'if env_mk is not None else')
        self.assertRegex(body, r'if env_msa is not None else')
        for name, km in modes.KIT_MODES.items():
            entry = self.table[km.server_mode]
            if set(km.overrides) & {modes.ENV_MK, modes.ENV_MSA}:
                self.assertGreater(
                    len(entry), 2, f"{name}: overrides on a mode without a W4 field would let EF2_W4 leak in"
                )
            for k in km.overrides:
                self.assertIn(
                    k,
                    (
                        modes.ENV_MK,
                        modes.ENV_MSA,
                        modes.ENV_GRAPH_BUDGET,
                        modes.ENV_GRAPH_CAPTURE,
                        modes.ENV_W4_IDPROBE,
                    ),
                )
        opt_src = open(os.path.join(os.path.dirname(self.server), "ef2_opt.py"), encoding="utf-8").read()
        self.assertRegex(
            opt_src, r'graph_budget_tokens = int\(os\.environ\.get\("' + modes.ENV_GRAPH_BUDGET + r'", "0"\)\)'
        )
        self.assertRegex(opt_src, r'graph_capture = os\.environ\.get\("' + modes.ENV_GRAPH_CAPTURE + r'", "1"\)')
        self.assertRegex(opt_src, r"def _over_graph_budget\(")

    def test_variant_map_against_the_pins(self):
        self.assertEqual(set(modes.SERVER_VARIANT.values()), {"fast", "full"})
        pins = _stubs.pins_or_none()
        if pins is None:
            self.skipTest("stock/PINS.json not found, skipping the variant-to-checkpoint check")
        for v in modes.VARIANTS:
            self.assertEqual(
                pins["variants"][v]["kit_variant"],
                modes.SERVER_VARIANT[v],
                f"PINS.json variants.{v}.kit_variant != modes.SERVER_VARIANT",
            )
            self.assertTrue(stack.variant_repo(v, pins).startswith("biohub/ESMFold2"), v)
            self.assertEqual(bool((pins["variants"][v]).get("msa")), modes.VARIANT_USES_MSA[v])

    def test_check_command_resolves_without_torch(self):
        from esmfold2_opt import cli

        rep = cli.activate("exact", "full_msa", dry_run=True)
        self.assertTrue(rep.get("dry_run"))
        self.assertEqual(rep["server_mode"], modes.KIT_MODES["exact"].server_mode)
        self.assertEqual(rep["server_line"], "opt7x")
        self.assertEqual(rep["overrides"], {})
        self.assertIn("fused", rep["levers_planned"])
        self.assertIn("kernel_key", rep)


if __name__ == "__main__":
    unittest.main()
