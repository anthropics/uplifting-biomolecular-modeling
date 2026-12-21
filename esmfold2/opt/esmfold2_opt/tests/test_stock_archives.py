"""Check the upstream source archives listed in stock/PINS.json."""

import json
import os
import re
import tarfile
import unittest

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TREE = os.path.dirname(os.path.dirname(PKG))
STOCK = os.path.join(TREE, "stock")


def _tree_present():
    return os.path.isfile(os.path.join(STOCK, "PINS.json"))


def recipe_paths(recipe: str) -> dict:
    """Parse the path lists in `archive_recipe` into {name: [paths]}."""
    m = re.search(r"\(([^)]*)\)", recipe)
    assert m, recipe
    return {
        part.split(":", 1)[0].strip(): part.split(":", 1)[1].split() for part in m.group(1).split(";") if ":" in part
    }


@unittest.skipUnless(_tree_present(), "release checkout not found (installed copy), skipping archive checks")
class TestStockArchives(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pins = json.load(open(os.path.join(STOCK, "PINS.json"), encoding="utf-8"))
        cls.paths = recipe_paths(cls.pins["archive_recipe"])

    def _archive(self, name):
        pin = self.pins["upstream"][name]
        path = os.path.join(TREE, pin["archive"])
        if not os.path.isfile(path):
            self.skipTest(
                f"{pin['archive']}: original source archive not found in this checkout (the original code is "
                f"installed online: {pin['install']})"
            )
        return pin, path

    def test_one_prefixed_tree_with_the_recipe_paths(self):
        for name in self.pins["upstream"]:
            pin, path = self._archive(name)
            prefix = f"{name}-{pin['commit'][:8]}/"
            with tarfile.open(path, "r:gz") as tf:
                members = tf.getnames()
            outside = [m for m in members if not (m.startswith(prefix) or m == prefix.rstrip("/"))]
            self.assertTrue(members and not outside, f"{pin['archive']}: members outside {prefix}: {outside[:5]}")
            self.assertIn(name, self.paths, f"archive_recipe names no paths for {name}")
            rel = {m[len(prefix) :] for m in members}
            for p in self.paths[name]:
                self.assertTrue(
                    p in rel or any(r.startswith(p + "/") for r in rel), f"{pin['archive']}: recipe path {p} missing"
                )

    def test_the_files_setup_py_opens_are_in_the_archive(self):
        for name in self.pins["upstream"]:
            pin, path = self._archive(name)
            prefix = f"{name}-{pin['commit'][:8]}/"
            with tarfile.open(path, "r:gz") as tf:
                rel = {m[len(prefix) :] for m in tf.getnames()}
                if "setup.py" not in rel:
                    continue
                setup_py = tf.extractfile(prefix + "setup.py").read().decode("utf-8")
            opened = sorted(set(re.findall(r"""open\(\s*["']([^"']+)["']""", setup_py)))
            self.assertTrue(opened, f"{pin['archive']}: setup.py opens no file (the lock has nothing to check)")
            for f in opened:
                self.assertTrue(
                    f in rel, f"{pin['archive']}: setup.py opens {f}, which the archive omits (pip cannot build it)"
                )
                self.assertIn(
                    f,
                    self.paths.get(name, []),
                    f"{pin['archive']}: setup.py opens {f}, which archive_recipe's path list omits",
                )


if __name__ == "__main__":
    unittest.main()
