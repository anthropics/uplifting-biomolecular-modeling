"""Tests for staging, input handling, output listings and stock/check_pins.py.

Needs numpy but not torch or a GPU.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from opt_core.gates import sha256_file

from proteinmpnn_opt import inputs, modes, outputs, stack, stage

TREE = stack.tree_home()
sys.path.insert(0, os.path.join(TREE, "stock"))
import check_pins  # noqa: E402


class TestStage(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_stage_base_overlays_the_worker_into_the_parser_copy(self):
        p = stage.stage_base(os.path.join(self.tmp, "s"))
        for f in stage.OVERLAY_BASE:
            dst = os.path.join(p[modes.PARSER_DIR], "kit", f)
            self.assertTrue(os.path.isfile(dst))
            self.assertEqual(
                sha256_file(dst), sha256_file(os.path.join(stack.kit_home(), modes.WORKER_DIR, "addon", f))
            )
        self.assertTrue(os.path.isfile(p["worker"]))
        self.assertTrue(os.path.isfile(p["fast_parse"]))
        self.assertEqual(os.path.basename(p["worker_lowmem"]), stage.LOWMEM_WORKER)
        self.assertTrue(os.path.isfile(p["worker_lowmem"]))
        self.assertFalse(os.path.exists(os.path.join(stack.parser_dir(), "kit", "mpnn_worker2.py")))


class TestInputs(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_unassigned_is_upstreams_none(self):
        """Check that the default chain ID file is a single JSON null, so all chains are designed."""
        p = inputs.write_unassigned(os.path.join(self.tmp, inputs.UNASSIGNED))
        self.assertEqual(p, os.path.join(self.tmp, inputs.UNASSIGNED))
        lines = open(p).read().splitlines()
        self.assertEqual(lines, ["null"])
        self.assertIsNone(json.loads(lines[0]))
        parsed = os.path.join(self.tmp, "p.jsonl")
        with open(parsed, "w") as fh:
            fh.write(json.dumps({"name": "t1", "seq_chain_B": "AA", "seq_chain_A": "GG", "seq_chain_C": "WW"}) + "\n\n")
            fh.write(json.dumps({"name": "t2", "seq_chain_A": "M"}) + "\n")
        self.assertEqual(inputs.parse_count(parsed), 2)

    def test_a_single_pdb_is_an_input(self):
        pdb = os.path.join(self.tmp, "one.pdb")
        open(pdb, "w").write("ATOM\n")
        self.assertEqual(inputs.classify(pdb), "pdb")
        self.assertEqual(inputs.classify(self.tmp), "dir")

    def test_a_missing_input_is_refused_by_name(self):
        with self.assertRaises(inputs.InputError):
            inputs.classify(os.path.join(self.tmp, "nothing"))


class TestOutputs(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _pass(self, name, fa, arr):
        d = os.path.join(self.tmp, name)
        for sub in ("seqs", "scores", "probs"):
            os.makedirs(os.path.join(d, sub))
        open(os.path.join(d, "seqs", "t.fa"), "w").write(fa)
        np.savez(os.path.join(d, "scores", "t.npz"), score=np.array([0.5], dtype=np.float32))
        np.savez(
            os.path.join(d, "probs", "t.npz"), probs=arr, chain_order=np.array(["A"]), mask=np.ones(3, dtype=np.float32)
        )
        return d

    def test_listing(self):
        a = self._pass("a", ">t\nMKV\n", np.array([[0.1, 0.9]], dtype=np.float32))
        la = outputs.listing(a, "soluble")
        self.assertEqual(la, ["seqs/t.fa", "scores/t.npz", "probs/t.npz"])
        self.assertEqual(outputs.counts(la), {"seqs": 1, "scores": 1, "probs": 1})


class TestStockPins(unittest.TestCase):
    def test_pins_match_the_carried_sources(self):
        pins = check_pins.load_pins()
        self.assertIn(f"git -C $MPNN_DIR checkout {pins['upstream']['commit']}", pins["upstream"]["install"])
        sor = pins["pinned_stack"]
        for k in ("base", "python", "torch", "cuda", "numpy", "lock", "stack_key", "tested_on"):
            self.assertIsInstance(sor[k], str, k)
        self.assertTrue(os.path.isfile(os.path.join(TREE, sor["lock"])), sor["lock"])
        self.assertNotIn("image", sor)
        self.assertNotIn("status", sor)
        self.assertEqual(set(pins["variants"]), set(modes.VARIANTS))
        for v in modes.VARIANTS:
            self.assertIn(pins["variants"][v]["weights"], pins["weights"])
            self.assertRegex(pins["weights"][v]["sha256"], r"^[0-9a-f]{64}$", v)
        self.assertEqual(
            pins["kit_directories"], [f"opt/forward/{modes.WORKER_DIR}", f"opt/forward/{modes.PARSER_DIR}"]
        )
        self.assertEqual(check_pins.check_snapshot(), [])

    def test_check_pins_refuses_only_what_a_pass_cannot_run_without(self):
        tmp = tempfile.mkdtemp()
        try:
            pins = check_pins.load_pins()
            bad, detail = check_pins.check_clone(pins, "soluble", tmp)
            self.assertTrue(any("does not contain protein_mpnn_run.py" in b for b in bad), bad)
            self.assertIsNone(detail["head"])
            self.assertFalse(
                [b for b in bad if "git" in b and "protein_mpnn_run.py" not in b and "weights" not in b], bad
            )
            self.assertTrue(any("git can't read the commit" in n for n in detail["notes"]), detail["notes"])
            self.assertEqual(detail["pinned_commit"], pins["upstream"]["commit"])
            ck = os.path.join(tmp, "ck")
            os.makedirs(os.path.join(ck, "soluble_model_weights"))
            open(os.path.join(ck, "protein_mpnn_run.py"), "w").write("# upstream\n")
            open(os.path.join(ck, "soluble_model_weights", "v_48_020.pt"), "wb").write(b"w")
            bad, detail = check_pins.check_clone(pins, "soluble", ck)
            self.assertEqual(bad, [])
            self.assertEqual(len(detail["notes"]), 1)
            self.assertEqual(detail["weights"]["verdict"], "not_pinned")
            with mock.patch.object(check_pins, "git_head", return_value="0" * 40):
                bad, detail = check_pins.check_clone(pins, "soluble", ck)
            self.assertEqual(len(bad), 1, bad)
            self.assertIn(f"is at commit {'0' * 40}, not the tested commit {pins['upstream']['commit']}", bad[0])
            self.assertIn("git -C", bad[0])
            self.assertEqual(detail["notes"], [])
            self.assertEqual(detail["head"], "0" * 40)
            with mock.patch.object(check_pins, "git_head", return_value=pins["upstream"]["commit"]):
                self.assertEqual(check_pins.check_clone(pins, "soluble", ck), ([], mock.ANY))
                self.assertEqual(check_pins.check_clone(pins, "soluble", ck)[1]["notes"], [])
            out = subprocess.run(
                [
                    sys.executable, "-I", os.path.join(TREE, "stock", "check_pins.py"), "--variant", "soluble",
                    "--mpnn-dir", ck, "--json",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertTrue(json.loads(out.stdout)["pinned"])
            self.assertIn("check_pins: note: ", out.stderr)
            self.assertNotIn("tracked_files", json.dumps(pins))
            bad, _ = check_pins.check_clone(pins, "soluble", os.path.join(tmp, "nope"))
            self.assertTrue(any("not a directory" in b for b in bad))
            out = subprocess.run(
                [
                    sys.executable, "-I", os.path.join(TREE, "stock", "check_pins.py"), "--variant", "soluble",
                    "--mpnn-dir", tmp, "--json",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(out.returncode, 3)
            self.assertFalse(json.loads(out.stdout)["pinned"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_the_weights_file_of_a_pass_is_named_never_refused(self):
        """Check that weights files are hashed and reported, and that only a missing file is an error."""
        pins = check_pins.load_pins()
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        wdir = os.path.join(tmp, "vanilla_model_weights")
        os.makedirs(wdir)
        self.assertEqual(check_pins.weights_file(pins, "vanilla", mpnn_dir=tmp), os.path.join(wdir, "v_48_020.pt"))
        self.assertEqual(
            check_pins.weights_file(pins, "soluble", mpnn_dir="/m", model_name="my_model"),
            "/m/soluble_model_weights/my_model.pt",
        )
        for v in check_pins.VARIANTS:
            self.assertEqual(os.path.dirname(check_pins.weights_file(pins, v, mpnn_dir="/m")), f"/m/{v}_model_weights")
        own = os.path.join(wdir, "my_model.pt")
        open(own, "wb").write(b"other bytes, not the repository's")
        sha = sha256_file(own)
        not_pinned = (
            f"weights sha256={sha[:12]} NOT PINNED: these are not the tested weights listed in "
            "stock/PINS.json. Using them anyway"
        )
        bad, rec = check_pins.check_weights(pins, own)
        self.assertEqual(
            (bad, rec), ([], {"file": own, "sha256": sha, "pinned": None, "verdict": "not_pinned", "line": not_pinned})
        )
        with mock.patch.object(check_pins, "sha256", return_value=pins["weights"]["vanilla"]["sha256"]):
            bad, rec = check_pins.check_weights(pins, own)
        self.assertEqual(
            (bad, rec["pinned"], rec["verdict"], rec["line"]),
            (
                [],
                "vanilla_model_weights/v_48_020.pt",
                "pinned",
                "weights=vanilla_model_weights/v_48_020.pt sha256=c9cb4a671d79 (pinned)",
            ),
        )
        absent = os.path.join(wdir, "absent.pt")
        bad, rec = check_pins.check_weights(pins, absent)
        self.assertEqual((bad, rec["sha256"], rec["line"]), ([f"weights file not found: {absent}"], None, None))
        bad, detail = check_pins.check_clone(pins, "vanilla", tmp, model_name="my_model")
        self.assertFalse(any("my_model" in b or "weights" in b for b in bad), bad)
        self.assertEqual(detail["weights"]["line"], not_pinned)
        bad, detail = check_pins.check_clone(pins, "vanilla", tmp, model_name="absent")
        self.assertIn(f"weights file not found: {absent}", bad)
        self.assertIsNone(detail["weights"]["line"])
        out = subprocess.run(
            [
                sys.executable, "-I", os.path.join(TREE, "stock", "check_pins.py"), "--variant", "vanilla",
                "--mpnn-dir", tmp, "--model-name", "my_model", "--json",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(out.returncode, 3, out.stderr)
        self.assertIn(f"check_pins: {not_pinned}\n", out.stderr)
        self.assertFalse([l for l in out.stderr.splitlines() if "my_model" in l and "NOT PINNED" not in l], out.stderr)
        d = json.loads(out.stdout)
        self.assertEqual(
            (d["detail"]["weights"]["file"], d["detail"]["weights"]["sha256"], d["detail"]["weights"]["verdict"]),
            (own, sha, "not_pinned"),
        )
        quiet = subprocess.run(
            [
                sys.executable, "-I", os.path.join(TREE, "stock", "check_pins.py"), "--variant", "vanilla",
                "--mpnn-dir", tmp, "--model-name", "my_model", "--quiet",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual((quiet.returncode, quiet.stdout, quiet.stderr), (3, "", ""))
