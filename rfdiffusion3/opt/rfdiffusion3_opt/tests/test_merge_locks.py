"""Tests that settings and entry points are defined once or kept in sync."""

import os
import re
import unittest

from .. import _autoload, cli, manifest, modes, registry, report, stack

TREE = registry.tree_home()
PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _code_only(path):
    """Return a file's code without docstrings or comment lines."""
    text = open(path, encoding="utf-8", errors="replace").read()
    lines = text.splitlines()
    if path.endswith(".py"):
        import ast

        tree = ast.parse(text)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Expr)
                and isinstance(getattr(node, "value", None), ast.Constant)
                and isinstance(node.value.value, str)
            ):
                for i in range(node.lineno - 1, node.end_lineno):
                    lines[i] = ""
    return "\n".join(l for l in lines if not l.lstrip().startswith("#"))


def _house_files():
    out = []
    for root, dirs, files in os.walk(TREE):
        if registry.KIT_RELPATH.replace("/", os.sep) in root or "__pycache__" in root or ".pytest_cache" in root:
            continue
        for f in files:
            if f.endswith((".py", ".sh", ".env", ".md", ".json", ".toml", ".txt", ".pth")):
                out.append(os.path.join(root, f))
    return out


class TestMergeLocks(unittest.TestCase):
    def test_one_mode_table(self):
        for switch in ("RFD3_HOIST", "RFD3_FZT"):
            pattern = re.compile(switch + r'''["']?\s*[:=]\s*["']?1\b''')
            hits = []
            for p in _house_files():
                if "/tests/" in p or not p.endswith((".py", ".sh", ".env")):
                    continue
                if pattern.search(_code_only(p)):
                    hits.append(p)
            rels = sorted(os.path.relpath(p, TREE) for p in hits)
            self.assertTrue(set(rels) <= {"opt/rfdiffusion3_opt/modes.py"}, (switch, rels))

    def test_autoload_restates_the_table(self):
        """Check that `_autoload` constants match their sources."""
        self.assertEqual(_autoload.MODES, modes.MODES)
        self.assertEqual(_autoload.EXIT_NOT_ACTIVE, report.EXIT_NOT_ACTIVE)
        self.assertEqual(_autoload.ENV, cli.ENV_MODE)
        self.assertIs(report.TAG, _autoload.TAG)
        self.assertEqual(report.PREFIX, "[%s]" % _autoload.TAG)
        self.assertEqual(_autoload.TRIGGERS, ("rfd3",))
        from .. import det

        self.assertEqual(
            set(_autoload.ENV_NAMES), {cli.ENV_MODE, report.ENV_ALLOW_PARTIAL, manifest.CACHE_ENV, det.ENV_LEVEL}
        )
        self.assertEqual(tuple(stack.PACKAGE_ENV), _autoload.ENV_NAMES)
        code = _code_only(os.path.join(PKG, "_autoload.py"))
        top = [l for l in code.splitlines() if l.startswith(("import ", "from "))]
        self.assertEqual(top, ["import os", "import sys"])
        self.assertIsNone(_autoload.FINDER)
        s = _autoload.spec()
        self.assertEqual(
            (s.env, s.package, s.tag, s.triggers, s.exit_not_active, s.on_unknown),
            ("RFDIFFUSION3_OPT", "rfdiffusion3_opt", "rfdiffusion3-opt", ("rfd3",), 3, "exit_now"),
        )
        self.assertEqual(s.modes, modes.MODES)

    def test_no_lever_switch_in_configs(self):
        for f in os.listdir(os.path.join(TREE, "configs")):
            text = open(os.path.join(TREE, "configs", f), encoding="utf-8").read()
            for line in text.splitlines():
                code = line.split("#", 1)[0]
                for name in list(stack.lever_names()) + list(stack.upstream_switches()):
                    self.assertNotRegex(code, rf"\b{name}=", f"{f}: sets {name}")
            self.assertNotIn(
                "RFDIFFUSION3_OPT=",
                text.replace("RFDIFFUSION3_OPT=exact|fast|off", "").replace("RFDIFFUSION3_OPT=exact rfd3", ""),
            )

    def test_run_sh_commands(self):
        text = open(os.path.join(TREE, "run.sh"), encoding="utf-8").read()
        m = re.search(r'case "\$CMD" in ([a-z|]+)\)', text)
        self.assertEqual(sorted(m.group(1).split("|")), sorted(cli.COMMANDS))
        self.assertEqual(set(cli.COMMANDS), {"design", "check", "warm"})
        self.assertIsNone(re.search(r'case "\$MODE" in', text))
        self.assertIn("check_pins.py", text)
        self.assertIn("RFDIFFUSION3_STOCK_PYTHON", text)

    def test_one_stock_caller(self):
        callers = [
            p
            for p in _house_files()
            if re.search(r'''["']rfd3\.cli["']''', open(p, encoding="utf-8", errors="replace").read())
            and p.endswith(".py")
            and "/tests/" not in p
        ]
        self.assertEqual(sorted(os.path.relpath(p, TREE) for p in callers), ["opt/rfdiffusion3_opt/stock_design.py"])

    def test_no_det_switch_in_the_package(self):
        for f in os.listdir(PKG):
            if f.endswith(".py"):
                text = open(os.path.join(PKG, f), encoding="utf-8").read()
                self.assertNotRegex(text, r'os\.environ\[["\']FOUNDRY_DET_SCATTER', f)

    def test_kit_directory_holds_no_house_file(self):
        self.assertTrue(registry.check_tree()["ok"])
        self.assertFalse(os.path.exists(os.path.join(registry.kit_home(), "SHA256SUMS")))
        self.assertEqual(
            sorted(os.listdir(os.path.join(TREE, "opt", "forward"))), [os.path.basename(registry.kit_home())]
        )


if __name__ == "__main__":
    unittest.main()
