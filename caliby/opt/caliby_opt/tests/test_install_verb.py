"""Tests for `run.sh install` and the checksum check in `caliby_opt.weights`. CPU only."""

import hashlib
import io
import json
import os
import re
import stat
import subprocess
import sys
import tarfile
import tempfile
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
RUN_SH = os.path.join(TREE, "run.sh")
PINS = os.path.join(TREE, "stock", "PINS.json")

STUB = """#!/bin/bash
# Stub interpreter: logs each call to $STUB_LOG and exits with the matching STUB_RC_* code.
printf '%s\\n' "$*" >> "$STUB_LOG"
case "$*" in
  *"-I -c import os,sys"*) exit "${STUB_RC_PROBE:-1}" ;;
  *"-m pip install"*) exit "${STUB_RC_PIP:-0}" ;;
  *"check_pins.py"*) exit "${STUB_RC_PINS:-0}" ;;
  *"-m caliby_opt.weights"*) exit "${STUB_RC_WEIGHTS:-0}" ;;
  *) exit 0 ;;
esac
"""


class InstallVerbArguments(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="caliby_install_verb_")
        self.bin = os.path.join(self.tmp, "bin")
        os.makedirs(self.bin)
        self.stub = os.path.join(self.bin, "python")
        with open(self.stub, "w") as f:
            f.write(STUB)
        os.chmod(self.stub, os.stat(self.stub).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        self.log = os.path.join(self.tmp, "calls.log")

    def run_sh(self, args, **rc):
        env = {"PATH": self.bin + os.pathsep + "/usr/bin:/bin", "HOME": self.tmp, "STUB_LOG": self.log}
        env.update({f"STUB_RC_{k.upper()}": str(v) for k, v in rc.items()})
        r = subprocess.run(["bash", RUN_SH] + args, capture_output=True, text=True, env=env, cwd=self.tmp)
        lines = open(self.log).read().splitlines() if os.path.exists(self.log) else []
        self.probes = [c for c in lines if c.startswith("-I -c import os,sys")]
        return r.returncode, r.stdout + r.stderr, [c for c in lines if not c.startswith("-I -c import os,sys")]

    def test_install_runs_pip_then_the_pin_check(self):
        rc, out, calls = self.run_sh(["install"])
        self.assertEqual(rc, 0, out)
        self.assertEqual(
            calls,
            [f"-m pip install -e {TREE}/../common/opt_core -e {TREE}/opt", f"{TREE}/stock/check_pins.py"],
            calls,
        )
        self.assertEqual(len(self.probes), 1, self.probes)

    def test_weights_dir_adds_the_weights_step_last(self):
        for args in (["install", "--weights", "/data/model_params"], ["install", "--weights=/data/model_params"]):
            if os.path.exists(self.log):
                os.remove(self.log)
            rc, out, calls = self.run_sh(args)
            self.assertEqual(rc, 0, out)
            self.assertEqual(calls[2:], ["-m caliby_opt.weights /data/model_params"], calls)
            self.assertEqual(len(calls), 3, calls)

    def test_usage_errors_call_nothing(self):
        for args in (
            ["install", "--weights"],
            ["install", "--weights", "--bogus"],
            ["install", "--weights="],
            ["install", "--bogus"],
            ["install", "extra"],
            ["install", "--mode", "fast"],
            ["install", "--config", "h100"],
            ["--config", "h100", "install"],
        ):
            if os.path.exists(self.log):
                os.remove(self.log)
            rc, out, calls = self.run_sh(args)
            self.assertEqual(rc, 2, (args, out))
            self.assertEqual(calls, [], (args, calls))
            self.assertEqual(self.probes, [], (args, self.probes))

    def test_a_failed_step_stops_the_sequence_with_its_code(self):
        rc, out, calls = self.run_sh(["install", "--weights", "/w"], pip=1)
        self.assertEqual((rc, len(calls)), (1, 1), (out, calls))
        self.assertIn("run.sh: pip install failed", out)
        os.remove(self.log)
        rc, out, calls = self.run_sh(["install", "--weights", "/w"], pins=3)
        self.assertEqual((rc, len(calls)), (3, 2), (out, calls))
        self.assertIn("are not the required versions", out)
        os.remove(self.log)
        rc, out, calls = self.run_sh(["install", "--weights", "/w"], weights=1)
        self.assertEqual((rc, len(calls)), (1, 3), (out, calls))

    def test_a_tree_already_installed_skips_pip_by_name(self):
        """Check that install skips pip when the kit is already installed, as in a read-only image."""
        rc, out, calls = self.run_sh(["install", "--weights", "/w"], probe=0)
        self.assertEqual(rc, 0, out)
        self.assertIn("are already installed", out)
        self.assertEqual(calls, [f"{TREE}/stock/check_pins.py", "-m caliby_opt.weights /w"], calls)
        self.assertEqual(len(self.probes), 1, self.probes)


class WeightsDigestGate(unittest.TestCase):
    def setUp(self):
        from caliby_opt import weights

        self.W = weights
        self.dir = tempfile.mkdtemp(prefix="caliby_weights_")
        self.payload = {
            "caliby/soluble_caliby.ckpt": b"ckpt-bytes",
            "caliby/caliby.ckpt": b"other-ckpt",
            "protpardelle-1c/weights/cc95_epoch3490.pth": b"pp-weights",
            "protpardelle-1c/configs/cc95.yaml": b"pp-config",
        }
        self.files = {
            k: {
                "sha256": hashlib.sha256(v).hexdigest(),
                "size_bytes": len(v),
                **({"ckpt": os.path.basename(k)[:-5]} if k.startswith("caliby/") else {}),
            }
            for k, v in self.payload.items()
        }
        self.calls = []

    def write(self, rel):
        p = os.path.join(self.dir, rel)
        if not os.path.exists(p):  # Upstream downloads a file only when it is absent.
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "wb") as f:
                f.write(self.payload[rel])

    def route(self, rel, info):
        def call():
            self.calls.append(rel)
            if rel.startswith("protpardelle-1c/"):
                for r in self.payload:
                    if r.startswith("protpardelle-1c/"):
                        self.write(r)
            else:
                self.write(rel)

        return call

    def fetch(self, **kw):
        out = io.StringIO()
        rc = self.W.fetch(
            self.dir,
            files=kw.pop("files", self.files),
            route=kw.pop("route", self.route),
            companions=kw.pop("companions", []),
            out=out,
            **kw,
        )
        return rc, out.getvalue()

    def test_all_fetched_and_pinned(self):
        rc, out = self.fetch()
        self.assertEqual(rc, 0, out)
        self.assertIn("WEIGHTS OK: 4/4", out)
        self.assertIn(f"export MODEL_PARAMS_DIR={self.dir}", out)
        self.assertEqual(
            self.calls,
            ["caliby/soluble_caliby.ckpt", "caliby/caliby.ckpt", "protpardelle-1c/weights/cc95_epoch3490.pth"],
        )
        for rel in self.files:
            self.assertTrue(os.path.isfile(os.path.join(self.dir, rel)))

    def test_a_present_file_is_kept_and_checked(self):
        self.write("caliby/caliby.ckpt")
        rc, out = self.fetch()
        self.assertEqual(rc, 0, out)
        self.assertIn("caliby/caliby.ckpt: present", out)
        self.assertNotIn("caliby/caliby.ckpt", self.calls)

    def test_companion_directories_are_fetched_when_absent_and_named(self):
        got = []

        def mpnn():
            got.append("proteinmpnn")
            os.makedirs(os.path.join(self.dir, "proteinmpnn"))

        rc, out = self.fetch(companions=[("proteinmpnn/", mpnn)])
        self.assertEqual(rc, 0, out)
        self.assertEqual(got, ["proteinmpnn"])
        self.assertIn("proteinmpnn/: fetching", out)
        rc, out = self.fetch(companions=[("proteinmpnn/", mpnn)])
        self.assertEqual(rc, 0, out)
        self.assertEqual(got, ["proteinmpnn"])
        self.assertIn("proteinmpnn/: present", out)

    def test_a_digest_off_the_pin_is_refused_by_name_and_left_in_place(self):
        p = os.path.join(self.dir, "caliby", "soluble_caliby.ckpt")
        os.makedirs(os.path.dirname(p))
        with open(p, "wb") as f:
            f.write(b"other bytes")
        rc, out = self.fetch()
        self.assertEqual(rc, 1, out)
        self.assertIn("FAILED: 1 of 4", out)
        self.assertIn("caliby/soluble_caliby.ckpt", out.splitlines()[-1])
        self.assertTrue(os.path.isfile(p))
        self.assertEqual(open(p, "rb").read(), b"other bytes")

    def test_a_file_without_an_upstream_route_is_refused(self):
        rc, out = self.fetch(
            route=lambda rel, info: None if rel.startswith("protpardelle-1c/") else self.route(rel, info)
        )
        self.assertEqual(rc, 1, out)
        self.assertIn("cannot download protpardelle-1c/weights/cc95_epoch3490.pth", out)

    def test_a_fetch_error_is_relayed(self):
        def broken(rel, info):
            def call():
                raise ConnectionError("network unreachable")

            return call

        rc, out = self.fetch(route=broken)
        self.assertEqual(rc, 1, out)
        self.assertIn("FAILED fetching caliby/soluble_caliby.ckpt: ConnectionError: network unreachable", out)
        self.assertEqual(os.listdir(self.dir), [])

    def test_a_fetch_that_leaves_no_file_is_refused(self):
        rc, out = self.fetch(route=lambda rel, info: (lambda: None))
        self.assertEqual(rc, 1, out)
        self.assertIn("caliby/soluble_caliby.ckpt is still missing", out)

    def test_usage(self):
        self.assertEqual(self.W.main([]), 2)
        self.assertEqual(self.W.main(["--weights"]), 2)
        self.assertEqual(self.W.main(["a", "b"]), 2)

    def test_pins_are_upstreams_constants(self):
        pins = json.load(open(PINS, encoding="utf-8"))
        arc = os.path.join(TREE, pins["upstream"]["caliby"]["archive"])
        with tarfile.open(arc) as t:
            member = next(n for n in t.getnames() if n.endswith("/caliby/weights.py"))
            weights_py = t.extractfile(member).read().decode("utf-8")
            api_py = t.extractfile(member.replace("/caliby/weights.py", "/caliby/api.py")).read().decode("utf-8")
        self.assertEqual(re.search(r'HF_REPO_ID = "([^"]+)"', weights_py).group(1), pins["weights"]["hf_repo"])
        registry = dict(
            re.findall(
                r'"([A-Za-z0-9_]+)":\s*"([^"]+\.ckpt)"', weights_py.split("MODEL_REGISTRY", 1)[1].split("}", 1)[0]
            )
        )
        dl = open(os.path.join(TREE, "stock", "src", "caliby", "download_model_params.sh"), encoding="utf-8").read()
        self.assertIn(f"snapshot_download('{pins['weights']['hf_repo']}'", dl)
        for rel, info in pins["weights"]["files"].items():
            if rel.startswith(self.W.CKPT_DIR):
                self.assertEqual(registry.get(info["ckpt"]), rel, rel)
            else:
                self.assertTrue(rel.startswith(self.W.PROTPARDELLE_DIR), rel)
        for d in (self.W.PROTPARDELLE_DIR.rstrip("/"),) + self.W.COMPANION_DIRS:
            self.assertIn(f'ensure_dir(f"{{model_params_path}}/{d}")', api_py, d)

    def test_the_lock_is_the_pinned_stack(self):
        pins = json.load(open(PINS, encoding="utf-8"))
        self.assertEqual(pins["pinned_stack"]["freeze"], "environment/requirements.lock")
        lock = [
            l.rstrip("\n")
            for l in open(os.path.join(TREE, pins["pinned_stack"]["freeze"]), encoding="utf-8")
            if l.strip() and not l.startswith("#")
        ]
        for name, pin in pins["upstream"].items():
            self.assertTrue(
                any(l.startswith(f"{name} @ git+{pin['repo']}") and l.endswith(f"@{pin['commit']}") for l in lock), name
            )
        self.assertIn(f"torch=={pins['pinned_stack']['torch'].split('+')[0]}", lock)
        self.assertIn(f"triton=={pins['pinned_stack']['triton']}", lock)
        self.assertEqual(len(lock), len(set(lock)))

    def test_upstream_route_table(self):
        rec = []
        up = types.ModuleType("caliby.weights")
        up.MODEL_REGISTRY = {"soluble_caliby": "caliby/soluble_caliby.ckpt", "caliby": "caliby/caliby.ckpt"}
        up.resolve_ckpt_path = lambda name: rec.append(("ckpt", name))
        up.ensure_dir = lambda path: rec.append(("dir", path))
        pkg = types.ModuleType("caliby")
        pkg.__path__ = []
        pkg.weights = up
        saved = {k: sys.modules.get(k) for k in ("caliby", "caliby.weights")}
        saved_env = {k: os.environ.get(k) for k in ("MODEL_PARAMS_DIR", "HF_HUB_OFFLINE")}
        sys.modules.update({"caliby": pkg, "caliby.weights": up})
        os.environ["HF_HUB_OFFLINE"] = "1"
        try:
            out = io.StringIO()
            route, companions = self.W.upstream_route(self.dir, out)
            self.assertEqual(os.environ["MODEL_PARAMS_DIR"], self.dir)
            self.assertNotIn("HF_HUB_OFFLINE", os.environ)
            self.assertIn("HF_HUB_OFFLINE is ignored", out.getvalue())
            route("caliby/soluble_caliby.ckpt", {"ckpt": "soluble_caliby", "sha256": None})()
            route("protpardelle-1c/configs/cc95.yaml", {"sha256": None})()
            self.assertIsNone(route("caliby/soluble_caliby_v1.ckpt", {"ckpt": "soluble_caliby_v1"}))
            self.assertIsNone(route("elsewhere/file.bin", {}))
            self.assertEqual([n for n, _ in companions], ["proteinmpnn/"])
            companions[0][1]()
        finally:
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        self.assertEqual(
            rec,
            [
                ("ckpt", "soluble_caliby"),
                ("dir", os.path.join(self.dir, "protpardelle-1c")),
                ("dir", os.path.join(self.dir, "proteinmpnn")),
            ],
        )


if __name__ == "__main__":
    unittest.main()
