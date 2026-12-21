"""Tests for the command line, the upstream and optimized code paths, and opt_manifest.json.

Uses stub upstream scripts and a stub worker, so no GPU is needed.
"""

import contextlib
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
import stat
from unittest import mock

from opt_core.gates import sha256_file

from proteinmpnn_opt import cli, inputs, kit_run, manifest, report, stack, stock_run

sys.path.insert(0, os.path.join(stack.tree_home(), "stock"))
import check_pins  # noqa: E402

PINNED = {"pinned": True, "findings": [], "detail": {"head": "8907e6671bfbfc92303b5f79c4b5e6ce47cdef57"}}
KIT = ["--save_score", "1", "--save_probs", "1"]  # Enable upstream's score and probability outputs.

STUB_PARSER = r'''
import json, sys
a = dict(zip(sys.argv[1::2], sys.argv[2::2]))
inp = a.get("--input_path") or [x for x in sys.argv if x.startswith("--input_path=")][0].split("=", 1)[1]
out = a.get("--output_path") or [x for x in sys.argv if x.startswith("--output_path=")][0].split("=", 1)[1]
import os
with open(out, "w") as fh:
    for f in sorted(os.listdir(inp), reverse=True):                                    # a listing order that is not name order, as a file system's may be
        if f.endswith(".pdb"):
            n = f[:-4]
            fh.write(json.dumps({"name": n, "seq_chain_A": "MKV", "seq_chain_B": "GLW", "num_of_chains": 2}) + "\n")
'''
STUB_RUN = r'''
import json, os, sys
a = dict(zip(sys.argv[1::2], sys.argv[2::2]))
out = a["--out_folder"]
os.makedirs(os.path.join(out, "seqs"), exist_ok=True)
for gate, sub in (("--save_score", "scores"), ("--save_probs", "probs")):
    if a.get(gate) == "1": os.makedirs(os.path.join(out, sub), exist_ok=True)
rows = [json.loads(line) for line in open(a["--jsonl_path"])] if "--jsonl_path" in a else [{"name": os.path.basename(a["--pdb_path"])[:-4]}]
for r in rows:
    with open(os.path.join(out, "seqs", r["name"] + ".fa"), "w") as fh:
        fh.write(">%s, seed=%s, git_hash=stub\nMKVGLW\n" % (r["name"], a.get("--seed")))
    if a.get("--save_score") == "1": open(os.path.join(out, "scores", r["name"] + ".npz"), "wb").write(b"NPZ")
    if a.get("--save_probs") == "1": open(os.path.join(out, "probs", r["name"] + ".npz"), "wb").write(b"NPZ")
json.dump({"env": {k: v for k, v in os.environ.items() if k.startswith(("PROTEINMPNN", "MPNN", "PYTHON"))}, "argv": sys.argv[1:], "cwd": os.getcwd()},
          open(os.path.join(out, "stub_seen.json"), "w"))
print("stub protein_mpnn_run.py ran")
'''
STUB_WORKER = r'''
import json, os, sys
a = {}
i = 1
while i < len(sys.argv):
    if i + 1 < len(sys.argv) and not sys.argv[i + 1].startswith("--"):
        a[sys.argv[i]] = sys.argv[i + 1]; i += 2
    else:
        a[sys.argv[i]] = True; i += 1
out = a["--out_folder"]
if os.environ.get("STUB_OOM"):
    sys.stderr.write("Traceback (most recent call last):\n  ...\ntorch.OutOfMemoryError: CUDA out of memory (mock)\n"); sys.exit(1)
if os.environ.get("STUB_EXIT"):
    sys.exit(int(os.environ["STUB_EXIT"]))
hyb = bool(a.get("--hybrid_gemm")); hyb_pass = hyb and os.environ.get("STUB_PROBE", "PASS") == "PASS"
probe = {"verdict": ("PROBE PASS -> (stub)" if hyb_pass else "PROBE FAIL -> (stub)") if hyb else "not requested", "device": "stub"}
if os.environ.get("STUB_TRITON") == "0" and (a.get("--x_all") or a.get("--fused_draw")):
    fd = {"verdict": "PROBE FAIL -> (stub)"}
    print("fused_draw: %s" % fd["verdict"]); print("fused_draw: REFUSED -> (stub)")
    print(json.dumps({"fused_draw_probe": fd, "refused": "fused_draw: triton unavailable"})); sys.exit(3)
os.makedirs(os.path.join(out, "seqs"), exist_ok=True)
if a.get("--inputs_ready"):  # Wait until the inputs have been written.
    import time
    t0 = time.time()
    while not os.path.exists(a["--inputs_ready"]) and time.time() - t0 < 60: time.sleep(0.005)
names = [json.loads(line)["name"] for line in open(a["--jsonl_path"])]
for name in names[:len(names) - int(os.environ.get("STUB_SHORT", "0"))]:
    open(os.path.join(out, "seqs", name + ".fa"), "w").write(">%s, seed=%s\nMKVGLW\n" % (name, a.get("--seed")))
chains = json.loads(open(a["--chain_id_jsonl"]).readline()) if a.get("--chain_id_jsonl") else "absent"          # line one, as protein_mpnn_run.py / the worker read it
json.dump({"flags": a, "chains": chains, "env": {k: v for k, v in os.environ.items() if k.startswith(("PROTEINMPNN", "MPNN"))}}, open(os.path.join(out, "stub_seen.json"), "w"))
if os.environ.get("STUB_CUDA"):
    print("fused_draw: PROBE PASS -> (stub)")
if hyb:
    print("hybrid_gemm: " + probe["verdict"])
print("[proteinmpnn-opt] Finished (stub)")
levers = {k: bool(a.get("--x_all")) or bool(a.get("--" + k)) for k in ("chunk_gemm", "cache_enc_ctx", "graph_rng", "single_graph", "fused_draw", "analytic_offsets", "stock_shape_enc")}
if not os.environ.get("STUB_CUDA"):
    levers["graph_rng"] = levers["single_graph"] = levers["fused_draw"] = False
for k in [x for x in os.environ.get("STUB_DROP", "").split(",") if x]:
    levers[k] = False
rec = {"mode": a.get("--mode"), "bb_batch": int(a.get("--bb_batch", 1)), "graph": False, "hybrid_gemm": hyb, "hybrid_gemm_active": hyb_pass,
       "hybrid_gemm_probe": probe, "n_fa": len(os.listdir(os.path.join(out, "seqs"))), "expected_fa": len(names), **levers,
       "lowmem": os.path.basename(sys.argv[0]) == "mpnn_worker2_lowmem.py"}
if not os.environ.get("STUB_NO_RECORD"):
    print(json.dumps(rec))
'''

H100 = {"name": "NVIDIA H100 80GB HBM3", "mem_mib": 81559, "cc": "9.0", "sm": "sm_90", "count": 1}
CMD_LINE_RE = re.escape(report.PREFIX) + r" CMD route=(?P<route>\S+) variant=(?P<variant>\S+) argv=(?P<argv>.+)"


def stub_stage_patch():
    """Patch stage_base to overwrite the staged worker and parser with stubs."""
    real_stage = kit_run._stage.stage_base

    def stub_stage(stage_dir):
        paths = real_stage(stage_dir)
        open(paths["worker"], "w").write(STUB_WORKER)
        open(paths["fast_parse"], "w").write(STUB_PARSER)
        open(paths["worker_lowmem"], "w").write(STUB_WORKER)
        return paths

    return mock.patch.object(kit_run._stage, "stage_base", stub_stage)


def git_checkout(path):
    """Make `path` a git checkout with one commit and return its HEAD."""
    if shutil.which("git") is None:
        raise unittest.SkipTest(
            "git binary not on PATH: cannot fabricate the stub ProteinMPNN checkout this class's setUp needs"
        )
    ident = ["-c", "user.name=stub", "-c", "user.email=stub@example.invalid"]
    subprocess.run(["git", "-C", path, "init", "-q"], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", path, *ident, "commit", "-q", "--allow-empty", "-m", "stub checkout"],
        check=True,
        capture_output=True,
    )
    return subprocess.run(
        ["git", "-C", path, "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()


def parsed_names(path):
    return [json.loads(ln)["name"] for ln in open(path, encoding="utf-8") if ln.strip()]


def cmd_lines(text):
    """Parse the CMD lines from captured stderr."""
    return [re.search(CMD_LINE_RE, ln).groupdict() for ln in text.splitlines() if re.search(CMD_LINE_RE, ln)]


def weights_rule_pins(variant, model_name=None, weights_file=None):
    """Run the real weights pin check against a stub checkout."""
    pins = check_pins.load_pins()
    bad, record = check_pins.check_weights(
        pins,
        weights_file
        or check_pins.weights_file(pins, variant, mpnn_dir=os.environ.get(stack.ENV_MPNN_DIR), model_name=model_name),
    )
    return {"pinned": not bad, "findings": bad, "detail": {**PINNED["detail"], "weights": record}}


def _run(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = cli.main(argv)
    return rc, out.getvalue(), err.getvalue()


class Base(unittest.TestCase):
    def setUp(self):
        stack.reset_for_tests()
        self._env = dict(os.environ)
        for k in stack.PACKAGE_ENV + (stack.ENV_MPNN_DIR, stack.ENV_TARGET_GPU, stack.ENV_TARGET_GPU_MEM):
            os.environ.pop(k, None)
        self.tmp = tempfile.mkdtemp()
        self.mpnn = os.path.join(self.tmp, "ProteinMPNN")
        os.makedirs(os.path.join(self.mpnn, "helper_scripts"))
        os.makedirs(os.path.join(self.mpnn, "soluble_model_weights"))
        os.makedirs(os.path.join(self.mpnn, "vanilla_model_weights"), exist_ok=True)
        open(os.path.join(self.mpnn, "helper_scripts", "parse_multiple_chains.py"), "w").write(STUB_PARSER)
        open(os.path.join(self.mpnn, "protein_mpnn_run.py"), "w").write(STUB_RUN)
        open(os.path.join(self.mpnn, "protein_mpnn_utils.py"), "w").write("# stub\n")
        self.head = git_checkout(self.mpnn)
        self.pdbs = os.path.join(self.tmp, "pdbs")
        os.makedirs(self.pdbs)
        for n in ("a1", "b2"):
            open(os.path.join(self.pdbs, n + ".pdb"), "w").write("ATOM\n")
        os.environ[stack.ENV_MPNN_DIR] = self.mpnn
        os.environ["MODEL_OPT_VERBOSE"] = "1"
        self.p_pins = mock.patch.object(stack, "check_pins", return_value=dict(PINNED))
        self.p_pins.start()
        self.p_gpu = mock.patch.object(stack, "gpu_info", return_value=None)
        self.p_gpu.start()
        # Treat the stub upstream scripts as unmodified.
        self.p_code = mock.patch.object(stack, "users_code", return_value=[])
        self.p_code.start()

    def tearDown(self):
        self.p_pins.stop()
        self.p_gpu.stop()
        self.p_code.stop()
        os.environ.clear()
        os.environ.update(self._env)
        shutil.rmtree(self.tmp, ignore_errors=True)
        stack.reset_for_tests()


class TestUsage(Base):
    def test_usage_and_unknown(self):
        self.assertEqual(_run([])[0], report.EXIT_USAGE)
        self.assertEqual(_run(["--help"])[0], report.EXIT_OK)
        self.assertEqual(_run(["frobnicate"])[0], report.EXIT_USAGE)
        rc, _, err = _run(["version"])
        self.assertEqual(rc, report.EXIT_USAGE)
        self.assertIn("unknown command 'version'", err)

    def test_check_dry_run_line(self):
        rc, out, err = _run(["check", "--mode", "exact", "--variant", "soluble"])
        # With no GPU, mode `exact` cannot enable its CUDA-graph optimizations.
        self.assertEqual(rc, report.EXIT_NOT_ACTIVE, err)
        self.assertIn("[proteinmpnn-opt] DRY-RUN mode=exact variant=soluble route=worker proteinmpnn=8907e667", err)
        self.assertIn("bb_batch=16", err)
        self.assertIn(
            "probe=measured at launch partial=graph_rng,single_graph,fused_draw reason=exact mode needs a "
            "GPU, but none is visible",
            err,
        )
        self.assertNotIn("NOT ACTIVE: partial activation", err)
        with mock.patch.dict(os.environ, {stack.ENV_ALLOW_PARTIAL: "1"}):
            rc, out, err = _run(["check", "--mode", "exact", "--variant", "soluble"])
        self.assertEqual(rc, 0, err)
        self.assertNotIn("NOT ACTIVE", err)
        self.assertIn(
            "[proteinmpnn-opt] PARTIAL allowed: graph_rng,single_graph,fused_draw: turned off because no GPU was found "
            "(mode=exact variant=soluble) (--allow-partial, recorded)\n",
            err,
        )
        with mock.patch.object(stack, "gpu_info", return_value=H100):
            rc, out, err = _run(["check", "--mode", "exact", "--variant", "soluble"])
        self.assertEqual(rc, 0, err)
        self.assertNotIn("partial=", err)
        self.assertNotIn("partial activation", err)
        self.assertNotIn("opted_out=", err)
        self.assertIn("hybrid_gemm", err.split(" levers=")[1].split(" ")[0])
        with mock.patch.object(stack, "gpu_info", return_value=H100):
            rc, out, err = _run(["check", "--mode", "exact", "--variant", "soluble", "--hybrid_gemm", "0"])
        self.assertEqual(rc, 0, err)
        self.assertIn(" opted_out=hybrid_gemm", err)
        self.assertNotIn("hybrid_gemm", err.split(" levers=")[1].split(" ")[0])
        rc, out, err = _run(["check", "--mode", "exact", "--variant", "soluble", "--json"])
        self.assertEqual(json.loads(out)["opted_out"], [])
        rc, _, err = _run(["check", "--mode", "fast"])
        self.assertEqual(rc, report.EXIT_NOT_ACTIVE)
        self.assertIn("[proteinmpnn-opt] ERROR: fast mode is not available for ProteinMPNN. Use --mode exact\n", err)
        self.assertNotIn("ACTIVE mode", err)
        rc, _, err = _run(["check", "--mode", "turbo"])
        self.assertEqual(rc, report.EXIT_USAGE)
        self.assertIn("unknown mode 'turbo': choose one of exact|off", err)
        rc, _, err = _run(["check", "--mode", "off"])
        self.assertEqual(rc, report.EXIT_USAGE)
        rc, _, err = _run(["check", "--mode", "exact", "--variant", "nope"])
        self.assertEqual(rc, report.EXIT_USAGE)
        self.assertIn("unknown variant 'nope'", err)

    def test_env_disagreement_and_off_for_kit_only_commands(self):
        os.environ[stack.ENV_MODE] = "exact"
        rc, _, err = _run(["check", "--mode", "off"])
        self.assertEqual(rc, report.EXIT_USAGE)
        self.assertIn("conflicts with", err)
        rc, _, err = _run(["warm", "--mode", "off"])
        self.assertEqual(rc, report.EXIT_USAGE)
        del os.environ[stack.ENV_MODE]
        rc, _, err = _run(["warm", "--mode", "fast"])
        self.assertEqual(rc, report.EXIT_NOT_ACTIVE)
        self.assertIn("fast mode is not available for ProteinMPNN. Use --mode exact", err)
        rc, _, err = _run(["design", "--input", self.pdbs, "--out", os.path.join(self.tmp, "out_nomode")])
        self.assertEqual(rc, report.EXIT_USAGE)
        self.assertEqual(
            err.strip().splitlines(),
            [
                (
                    "[proteinmpnn-opt] ERROR: --mode is required. Use --mode exact (faster, same results) or --mode "
                    "off (the original ProteinMPNN)"
                )
            ],
        )
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "out_nomode")))
        self.assertEqual(_run(["check"])[0], report.EXIT_USAGE)
        self.assertEqual(_run(["warm"])[0], report.EXIT_USAGE)
        os.environ[stack.ENV_MODE] = "fast"
        out = os.path.join(self.tmp, "out_fast")
        rc, _, err = _run(["design", "--input", self.pdbs, "--out", out])
        self.assertEqual(rc, report.EXIT_NOT_ACTIVE)
        self.assertIn("fast mode is not available", err)
        self.assertFalse(os.path.exists(out))
        del os.environ[stack.ENV_MODE]

    def test_mode_help_lists_the_shipped_modes_only(self):
        p = cli.argparse.ArgumentParser(prog="x")
        cli._common(p)
        text = p.format_help()
        self.assertIn("exact|off (required unless $PROTEINMPNN_OPT is set)", text)
        self.assertNotIn("fast|", text)
        self.assertNotIn("|fast", text)
        self.assertIn("--det {0,1}", text)

    def test_design_option_refusals(self):
        """Reject unknown options, optimization flags and conflicting input options."""
        out = os.path.join(self.tmp, "out")
        for toks, word in (
            (["--save", "8"], "--save is not an option of protein_mpnn_run.py"),
            (["--unknown", "x"], "--unknown is not an option"),
            (["--frobnicate"], "--frobnicate is not an option"),
            (["--x_all"], "--x_all is set automatically by --mode exact"),
            (["--jsonl_path", "p"], "--jsonl_path and --input can't be used together"),
        ):
            for mode in ("off", "exact"):
                rc, _, err = _run(["design", "--mode", mode, "--input", self.pdbs, "--out", out] + toks)
                self.assertEqual(rc, report.EXIT_USAGE, (mode, toks))
                self.assertIn(word, err)
                self.assertFalse(os.path.exists(out))
        for gone in (["--parser", "kit"], ["--quiet"], ["--json"]):
            rc, _, err = _run(["design", "--mode", "off", "--input", self.pdbs, "--out", out] + gone)
            self.assertEqual(rc, report.EXIT_USAGE, gone)
            self.assertIn(f"{gone[0]} is not an option of protein_mpnn_run.py", err)

    def test_exact_runs_upstream_for_options_its_worker_lacks(self):
        cases = (
            (["--seed", "3", *KIT, "--ca_only"], "--ca_only"),
            (["--score_only", "1", "--path_to_fasta", "x.fa"], "--score_only"),
            (["--seed", "3", "--tied_positions_jsonl", "t.jsonl", "--suppress_print", "1"], "--tied_positions_jsonl"),
            (
                ["--conditional_probs_only", "1", "--unconditional_probs_only", "1"],
                "--conditional_probs_only or --unconditional_probs_only",
            ),
            (["--backbone_noise", "0.2"], "--backbone_noise above 0"),
        )
        for i, (given, options) in enumerate(cases):
            runs = {}
            for mode in ("off", "exact"):
                stack.reset_for_tests()
                out = os.path.join(self.tmp, f"out_{mode}_{i}")
                with mock.patch.object(kit_run, "run", side_effect=AssertionError("the worker ran")):
                    rc, _, err = _run(["design", "--mode", mode, "--input", self.pdbs, "--out", out] + given)
                argv = json.load(open(os.path.join(out, "stub_seen.json")))["argv"]
                runs[mode] = rc, argv[argv.index("--path_to_model_weights") :]
            self.assertEqual(runs["exact"], runs["off"], err)
            self.assertIn(f"] WARNING: exact mode can't speed up {options}. This run used --mode off instead", err)
            self.assertNotIn("] ACTIVE ", err)
            man = manifest.read(out)
            self.assertEqual((man["active"], man["mode"], man["route"]), (False, "exact", "stock"))
        stack.reset_for_tests()
        out = os.path.join(self.tmp, "out_refused")
        rc, _, err = _run(
            [
                "design", "--mode", "exact", "--input", self.pdbs, "--out", out, "--ca_only",
                "--num_seq_per_target", "2", "--batch_size", "4",
            ]
        )
        self.assertEqual(rc, report.EXIT_NOT_ACTIVE, err)
        self.assertIn("NOT ACTIVE: nothing would be designed with --num_seq_per_target 2 and --batch_size 4.", err)
        self.assertEqual(os.listdir(out), [manifest.FILENAME])
        self.assertEqual(manifest.read(out)["refused"], ["--num_seq_per_target=2<--batch_size=4"])
        stack.reset_for_tests()
        out = os.path.join(self.tmp, "out_off_serves")
        shutil.rmtree(out, ignore_errors=True)
        rc, _, err = _run(
            ["design", "--mode", "off", "--input", self.pdbs, "--out", out, "--ca_only", "--backbone_noise", "0.2"]
        )
        self.assertEqual(rc, 0, err)
        seen = json.load(open(os.path.join(out, "stub_seen.json")))
        self.assertEqual(
            seen["argv"][seen["argv"].index("--path_to_model_weights") + 2 :], ["--ca_only", "--backbone_noise", "0.2"]
        )

    def test_exact_serves_the_design_pass_options_on_its_worker(self):
        os.environ[stack.ENV_ALLOW_PARTIAL] = "1"  # No GPU, so allow running without the CUDA-graph optimizations.
        out = os.path.join(self.tmp, "out_serves")
        given = [
            "--num_seq_per_target", "4", "--batch_size", "2", "--sampling_temp", "0.1 0.2",
            "--omit_AA_jsonl", "o.jsonl", "--bias_AA_jsonl", "b.jsonl", "--bias_by_res_jsonl", "r.jsonl",
            "--pssm_jsonl", "p.jsonl", "--pssm_multi", "0.3", "--pssm_bias_flag", "1", "--suppress_print", "1",
            "--path_to_model_weights", "", *KIT,
        ]
        with stub_stage_patch():
            rc, _, se = _run(["design", "--mode", "exact", "--input", self.pdbs, "--out", out] + given)
        self.assertEqual(rc, 0, se)
        self.assertNotIn("NOT ACTIVE", se)
        f = json.load(open(os.path.join(out, "stub_seen.json")))["flags"]
        self.assertEqual(
            (f["--seed"], f["--num_seq_per_target"], f["--batch_size"], f["--sampling_temp"]),
            ("0", "4", "2", "0.1 0.2"),
        )
        self.assertEqual(
            (
                f["--omit_AA_jsonl"],
                f["--bias_AA_jsonl"],
                f["--bias_by_res_jsonl"],
                f["--pssm_jsonl"],
                f["--pssm_multi"],
                f["--pssm_bias_flag"],
            ),
            ("o.jsonl", "b.jsonl", "r.jsonl", "p.jsonl", "0.3", "1"),
        )
        self.assertNotIn("--suppress_print", f)
        self.assertTrue(f["--path_to_model_weights"].endswith("/vanilla_model_weights"), f["--path_to_model_weights"])
        man = manifest.read(out)
        self.assertEqual((man["route"], man["mode"], man["refused"], man["stock_args"]), ("worker", "exact", [], given))
        one = os.path.join(self.tmp, "one.pdb")
        open(one, "w").write("ATOM\n")
        for chains_given, assigned in (
            ([], [["A", "B"], []]),
            (["--pdb_path_chains", "B"], [["B"], ["A"]]),
            (["--pdb_path_chains", "B A"], [["B", "A"], []]),
        ):
            stack.reset_for_tests()
            out = os.path.join(self.tmp, "out_one")
            shutil.rmtree(out, ignore_errors=True)
            with stub_stage_patch():
                rc, _, err = _run(
                    ["design", "--mode", "exact", "--input", one, "--out", out, "--seed", "3"] + chains_given + KIT
                )
            self.assertEqual(rc, 0, err)
            seen = json.load(open(os.path.join(out, "stub_seen.json")))
            self.assertEqual(seen["chains"], {"one": assigned})
            self.assertNotIn("--pdb_path_chains", seen["flags"])
            self.assertNotIn("--pdb_path", seen["flags"])
            self.assertFalse(os.path.exists(os.path.join(out, "parsed.jsonl")))
            cl = cmd_lines(err)
            self.assertEqual(len(cl), 2)
            self.assertIn("fast_parse.py", cl[0]["argv"])
            self.assertIn("one_pdb", cl[0]["argv"])
            man = manifest.read(out)
            self.assertEqual(
                (man["inputs"]["parser"], man["inputs"]["assigned"], man["inputs"]["n_items"], man["route"]),
                ("kit", None, 1, "worker"),
            )


class TestStockRoute(Base):
    def _python_without_site(self):
        """Return a Python launcher that sees no site-packages or user site."""
        w = os.path.join(self.tmp, "python_no_site.sh")
        open(w, "w").write("#!/bin/sh\nexec %s -S -s \"$@\"\n" % sys.executable)
        os.chmod(w, os.stat(w).st_mode | stat.S_IXUSR)
        return w

    def test_proof_child_is_handed_the_core_explicitly(self):
        os.environ["PYTHONPATH"] = stack.kit_home()
        env, removed = stock_run.clean_env()
        self.assertNotIn("PYTHONPATH", env)
        self.assertEqual(removed["pythonpath"], [stack.kit_home()])
        proof = stock_run.env_proof(env, python=self._python_without_site())
        self.assertTrue(proof["ok"], proof)
        self.assertEqual(proof["present"], [])
        self.assertEqual(proof["kit_dirs_on_path"], [])
        self.assertEqual(proof["core_root"], stock_run.core_root())
        self.assertNotIn(stock_run.core_root(), proof["sys_path"])
        self.assertEqual(proof["core_modules_loaded"], [])

    def test_proof_child_that_cannot_report_is_a_stock_error(self):
        os.environ["PYTHONPATH"] = stack.kit_home()
        env, _ = stock_run.clean_env()
        with mock.patch.object(stock_run, "core_root", return_value=os.path.join(self.tmp, "no_core_here")):
            with self.assertRaises(stock_run.StockError) as cm:
                stock_run.env_proof(env, python=self._python_without_site())
        self.assertIn("could not check the Python environment (exit code 1:", str(cm.exception))
        self.assertIn("No module named 'opt_core'", str(cm.exception))
        with self.assertRaises(stock_run.StockError) as cm:
            stock_run.env_proof(env, python=os.path.join(self.tmp, "no_python_here"))
        self.assertIn("could not check the Python environment", str(cm.exception))

    def test_off_is_fail_closed_on_an_unproven_environment(self):
        os.environ[stack.ENV_MODE] = "off"
        out = os.path.join(self.tmp, "out_off_unproven")
        with mock.patch.object(
            stock_run,
            "env_proof",
            side_effect=stock_run.StockError("could not check the Python environment (exit code 1: boom)"),
        ):
            rc, so, se = _run(["design", "--input", self.pdbs, "--out", out, "--seed", "7"])
        self.assertEqual(rc, report.EXIT_FAIL, se)
        self.assertIn("[proteinmpnn-opt] ERROR: could not check the Python environment (exit code 1: boom)", se)
        self.assertNotIn("ENV-CLEAN ok", se)
        self.assertFalse(os.path.exists(os.path.join(out, "stub_seen.json")))

    def test_off_runs_the_stub_stock_line_in_a_clean_env(self):
        os.environ[stack.ENV_MODE] = "off"
        os.environ["PROTEINMPNN_OPT_SOMETHING"] = "1"
        os.environ["MPNN_SOMETHING"] = "3"
        os.environ["PYTHONPATH"] = os.pathsep.join([stack.kit_home(), "/usr/lib/keepme"])
        out = os.path.join(self.tmp, "out_off")
        rc, so, se = _run(["design", "--input", self.pdbs, "--out", out, "--seed", "7"] + KIT)
        self.assertEqual(rc, 0, se)
        self.assertIn(
            "[proteinmpnn-opt] NOT ACTIVE: mode off runs the original ProteinMPNN (mode=off variant=vanilla) "
            "stock_args=--seed 7 --save_score 1 --save_probs 1",
            se,
        )
        self.assertIn("[proteinmpnn-opt] ENV-CLEAN ok", se)
        self.assertRegex(
            se,
            r"\[proteinmpnn-opt\] EXIT pid=\d+ mode=off variant=vanilla route=stock rc=0 inputs=2 n_seqs=2 n_scores=2 n_probs=2",
        )
        self.assertNotIn(" probe=", [ln for ln in se.splitlines() if "] EXIT pid=" in ln][0])
        seen = json.load(open(os.path.join(out, "stub_seen.json")))
        self.assertNotIn("PROTEINMPNN_OPT", seen["env"])
        self.assertNotIn("PROTEINMPNN_OPT_SOMETHING", seen["env"])
        self.assertNotIn("MPNN_SOMETHING", seen["env"])
        self.assertEqual(seen["env"]["MPNN_DIR"], self.mpnn)
        self.assertEqual(seen["env"].get("PYTHONPATH"), "/usr/lib/keepme")
        self.assertEqual(seen["env"]["PYTHONDONTWRITEBYTECODE"], "1")
        argv = seen["argv"]
        self.assertEqual(argv[argv.index("--seed") + 1], "7")
        self.assertEqual(
            argv[argv.index("--path_to_model_weights") + 1], os.path.join(self.mpnn, "vanilla_model_weights")
        )
        self.assertEqual(
            [a for a in argv if a.startswith("--")],
            ["--jsonl_path", "--out_folder", "--path_to_model_weights", "--seed", "--save_score", "--save_probs"],
        )
        self.assertEqual([f for f in os.listdir(out) if f.endswith(".jsonl")], ["parsed.jsonl"])
        self.assertIsNone(manifest.read(out)["inputs"]["assigned"])
        proof = json.load(open(os.path.join(out, stock_run.PROOF_FILE)))
        self.assertEqual(proof["present"], [])
        self.assertEqual(proof["kit_dirs_on_path"], [])
        self.assertIn("PROTEINMPNN_OPT", proof["removed"]["variables"])
        self.assertIn("MPNN_SOMETHING", proof["removed"]["variables"])
        self.assertEqual(proof["removed"]["pythonpath"], [stack.kit_home()])
        man = manifest.read(out)
        self.assertEqual((man["mode"], man["variant"], man["route"], man["exit_code"]), ("off", "vanilla", "stock", 0))
        self.assertFalse(man["active"])
        self.assertEqual(man["outputs"]["counts"], {"seqs": 2, "scores": 2, "probs": 2})
        self.assertEqual(man["stock_args"], ["--seed", "7"] + KIT)
        self.assertEqual(man["inputs"]["parser"], "stock")
        self.assertEqual(man["inputs"]["n_items"], 2)
        self.assertEqual(man["stock"]["env_proof"]["present"], [])
        self.assertEqual(
            man["outputs"]["listing"],
            ["seqs/a1.fa", "seqs/b2.fa", "scores/a1.npz", "scores/b2.npz", "probs/a1.npz", "probs/b2.npz"],
        )
        self.assertEqual(man["env"]["PROTEINMPNN_OPT"], "off")
        self.assertNotIn("staged", man["stock"])
        self.assertNotIn("sha256", json.dumps(man["inputs"]))
        self.assertNotIn("fa_headers", man["outputs"])
        self.assertEqual(parsed_names(man["inputs"]["parsed"]), ["b2", "a1"])
        self.assertNotIn("parsed_order", man["inputs"])
        self.assertEqual(seen["cwd"], os.getcwd())
        self.assertEqual(
            sorted(os.listdir(out)),
            ["opt_manifest.json", "parsed.jsonl", "probs", "scores", "seqs", stock_run.PROOF_FILE, "stub_seen.json"],
        )
        self.assertEqual([c["step"] for c in man["stock"]["commands"]], ["parse", "design"])
        design = man["stock"]["commands"][1]["cmd"]
        self.assertEqual(design[1], os.path.join(self.mpnn, "protein_mpnn_run.py"))
        self.assertEqual(design[2:], argv)
        self.assertEqual(
            man["stock"]["commands"][0]["cmd"][1], os.path.join(self.mpnn, "helper_scripts", "parse_multiple_chains.py")
        )
        cmds = cmd_lines(se)
        self.assertEqual(len(cmds), 2, se)
        self.assertEqual([(c["route"], c["variant"]) for c in cmds], [("stock", "vanilla")] * 2)
        self.assertEqual(shlex.split(cmds[1]["argv"]), design)
        self.assertIn("--seed 7", cmds[1]["argv"])
        self.assertIn("parse_multiple_chains.py", cmds[0]["argv"])
        self.assertLess(se.index("] ENV-CLEAN"), se.index("] CMD "))
        self.assertLess(se.index("] CMD "), se.index("] EXIT "))

    def test_off_runs_a_checkout_without_git(self):
        shutil.rmtree(os.path.join(self.mpnn, ".git"))
        out = os.path.join(self.tmp, "out_nogit")
        rc, _, se = _run(["design", "--mode", "off", "--input", self.pdbs, "--out", out])
        self.assertEqual(rc, 0, se)
        self.assertNotIn("Traceback", se)
        self.assertTrue(os.path.exists(os.path.join(out, "stub_seen.json")))
        self.assertEqual(len(cmd_lines(se)), 2)

    def test_off_with_parsed_jsonl_and_chain_id_jsonl(self):
        out = os.path.join(self.tmp, "out_p")
        parsed = os.path.join(self.tmp, "p.jsonl")
        open(parsed, "w").write(json.dumps({"name": "x", "seq_chain_A": "M", "seq_chain_C": "G"}) + "\n")
        cid = os.path.join(self.tmp, "cid.jsonl")
        open(cid, "w").write(json.dumps({"x": [["A"], ["C"]]}) + "\n")
        rc, _, se = _run(["design", "--mode", "off", "--input", parsed, "--out", out, "--chain_id_jsonl", cid])
        self.assertEqual(rc, 0, se)
        seen = json.load(open(os.path.join(out, "stub_seen.json")))
        self.assertEqual(seen["argv"][seen["argv"].index("--chain_id_jsonl") + 1], cid)
        man = manifest.read(out)
        self.assertEqual(
            (man["inputs"]["parsed"], man["inputs"]["parser"], man["inputs"]["assigned"]), (parsed, None, cid)
        )
        self.assertEqual(len(cmd_lines(se)), 1)

    def test_off_without_checkout_is_not_active(self):
        os.environ[stack.ENV_MPNN_DIR] = os.path.join(self.tmp, "nowhere")
        out = os.path.join(self.tmp, "out_x")
        with mock.patch.object(
            stack,
            "check_pins",
            return_value={"pinned": False, "findings": ["MPNN_DIR is not a directory"], "detail": {}},
        ):
            rc, _, se = _run(["design", "--mode", "off", "--input", self.pdbs, "--out", out])
        self.assertEqual(rc, report.EXIT_NOT_ACTIVE)
        self.assertIn("setup check failed", se)
        self.assertIn("EXIT pid=", se)
        self.assertIn("the run did not start", se)


class TestKitRoute(Base):
    def test_exact_stages_and_launches_the_worker(self):
        out = os.path.join(self.tmp, "out_exact")
        real_stage = kit_run._stage.stage_base

        def stub_stage(stage_dir):
            paths = real_stage(stage_dir)
            open(paths["worker"], "w").write(STUB_WORKER)
            open(paths["worker_lowmem"], "w").write(STUB_WORKER)
            open(paths["fast_parse"], "w").write(STUB_PARSER)
            return paths

        argv = [
            "design", "--mode", "exact", "--variant", "vanilla", "--input", self.pdbs, "--out", out, "--seed", "11",
        ] + KIT
        with mock.patch.object(kit_run._stage, "stage_base", stub_stage):
            rc, so, se = _run(argv)
        self.assertEqual(rc, 0, se)
        self.assertIn("] WARNING: exact mode found no GPU.", se)
        self.assertNotIn("] ACTIVE ", se)
        self.assertNotIn("] CMD route=kit", se)
        man = manifest.read(out)
        self.assertEqual(
            (man["active"], man["route"], man["outputs"]["counts"]),
            (False, "stock", {"seqs": 2, "scores": 2, "probs": 2}),
        )
        shutil.rmtree(out)
        stack.reset_for_tests()
        with mock.patch.object(kit_run._stage, "stage_base", stub_stage):
            rc, so, se = _run(argv + ["--allow-partial"])
        self.assertEqual(rc, 0, se)
        self.assertIn("[proteinmpnn-opt] ACTIVE mode=exact variant=vanilla proteinmpnn=8907e667 gpu=none levers=", se)
        self.assertIn(
            "stream,sort_by_length,chunk_gemm,cache_enc_ctx,graph_rng,single_graph,fused_draw,analytic_offsets,stock_shape_enc,hybrid_gemm,lowmem,bb_batch=16 "
            "fallbacks=none partial=graph_rng,single_graph,fused_draw allow_partial=yes",
            se,
        )
        self.assertRegex(
            se,
            r"EXIT pid=\d+ mode=exact variant=vanilla route=worker rc=0 inputs=2 n_seqs=2 wall_s=[0-9.]+ probe=PASS partial=graph_rng,single_graph,fused_draw allow_partial=yes exit=0",
        )
        self.assertIn(
            "[proteinmpnn-opt] PARTIAL allowed: graph_rng,single_graph,fused_draw: turned off because no GPU was found "
            "(mode=exact variant=vanilla) (--allow-partial, recorded)\n",
            se,
        )
        self.assertNotIn("NOT ACTIVE", se)
        seen = json.load(open(os.path.join(out, "stub_seen.json")))
        f = seen["flags"]
        self.assertEqual(
            (f["--mode"], f["--bb_batch"], f.get("--sort_by_length"), f.get("--x_all")), ("stream", "16", True, True)
        )
        self.assertEqual(f["--seed"], "11")
        self.assertEqual(f["--path_to_model_weights"], os.path.join(self.mpnn, "vanilla_model_weights"))
        # Without --chain_id_jsonl the worker gets a `null` line, so every chain is designed.
        self.assertEqual(os.path.basename(f["--chain_id_jsonl"]), inputs.UNASSIGNED)
        self.assertIsNone(seen["chains"])
        self.assertFalse(os.path.exists(f["--chain_id_jsonl"]))
        man = manifest.read(out)
        self.assertIsNone(man["inputs"]["assigned"])
        self.assertEqual(parsed_names(man["inputs"]["parsed"]), ["b2", "a1"])
        self.assertNotIn("parsed_order", man["inputs"])
        cmds = cmd_lines(se)
        self.assertEqual(len(cmds), 2, se)
        self.assertEqual([(c["route"], c["variant"]) for c in cmds], [("kit", "vanilla")] * 2)
        cmds = cmds[1:]
        kit_cmd = shlex.split(cmds[0]["argv"])
        self.assertEqual(os.path.basename(kit_cmd[1]), "mpnn_worker2_lowmem.py")
        self.assertIn("--seed 11", cmds[0]["argv"])
        self.assertIn("--x_all", kit_cmd)
        self.assertEqual(kit_cmd, [c for c in man["kit"]["commands"] if c["step"] == "design"][0]["cmd"])
        self.assertLess(se.index("] ACTIVE "), se.index("] CMD "))
        self.assertLess(se.index("] CMD "), se.index("] EXIT "))
        self.assertNotIn("--backbone_noise", f)
        self.assertEqual((f["--save_score"], f["--save_probs"]), ("1", "1"))
        self.assertEqual(
            (f["--num_seq_per_target"], f["--batch_size"], f["--sampling_temp"], f["--omit_AAs"], f["--model_name"]),
            ("1", "1", "0.1", "X", "v_48_020"),
        )
        self.assertEqual(man["stock_args"], ["--seed", "11"] + KIT)
        self.assertEqual(seen["env"]["MPNN_DIR"], self.mpnn)
        self.assertNotIn("PROTEINMPNN_OPT", seen["env"])
        # Nothing is staged in the output folder.
        self.assertFalse(os.path.exists(os.path.join(out, "_stage")))
        self.assertIn(os.sep + "mpnn_pdb_parser" + os.sep + "kit" + os.sep, kit_cmd[1])
        self.assertEqual(sorted(os.listdir(out)), ["opt_manifest.json", "parsed.jsonl", "seqs", "stub_seen.json"])
        man = manifest.read(out)
        self.assertTrue(man["active"])
        self.assertEqual(man["applied"], "launched")
        self.assertEqual(man["route"], "worker")
        self.assertEqual(
            (man["exit_code"], man["partial"], man["allow_partial"]),
            (0, ["graph_rng", "single_graph", "fused_draw"], True),
        )
        self.assertEqual(
            man["levers_applied"],
            [
                "stream", "sort_by_length", "chunk_gemm", "cache_enc_ctx", "analytic_offsets", "stock_shape_enc",
                "hybrid_gemm", "lowmem",
            ],
        )
        self.assertEqual(man["kit"]["worker_record"]["mode"], "stream")
        self.assertEqual(man["env"][stack.ENV_ALLOW_PARTIAL], None)
        self.assertEqual(man["kit"]["lines"], {"probe": ["hybrid_gemm: PROBE PASS -> (stub)"]})
        self.assertEqual(man["inputs"]["parser"], "kit")
        self.assertEqual(
            man["line"],
            "kit/mpnn_worker2.py <stock args> --mode stream --bb_batch 16 --sort_by_length --x_all --hybrid_gemm "
            "(run as kit/mpnn_worker2_lowmem.py: + the low-memory featuriser and decoding-order mask, lowmem.py)",
        )
        self.assertEqual(man["kit"]["lowmem"], {"executable": "mpnn_worker2_lowmem.py"})
        self.assertEqual((man["opted_out"], man["refused"]), ([], []))
        self.assertIsNone(man["stock"])
        # The kit's required files are still present.
        n_ok, bad = stack.check_kits()
        self.assertEqual(bad, [])

    def test_a_failed_startup_test_runs_upstream(self):
        out = os.path.join(self.tmp, "out_no_triton")
        argv = [
            "design", "--mode", "exact", "--variant", "soluble", "--input", self.pdbs, "--out", out, "--seed", "11",
        ] + KIT
        with stub_stage_patch(), mock.patch.dict(os.environ, {"STUB_CUDA": "1", "STUB_TRITON": "0"}), mock.patch.object(
            stack, "gpu_info", return_value=H100
        ):
            rc, so, se = _run(argv)
        self.assertEqual(rc, 0, se)
        self.assertIn(
            "] WARNING: exact mode failed a startup test because (stub). This run used --mode off instead", se
        )
        man = manifest.read(out)
        self.assertEqual(
            (man["active"], man["route"], man["outputs"]["counts"]),
            (False, "stock", {"seqs": 2, "scores": 2, "probs": 2}),
        )

    def test_note_lines_name_what_the_options_imply_on_both_routes(self):
        os.environ[stack.ENV_ALLOW_PARTIAL] = "1"  # Allow running without the CUDA-graph optimizations.
        note = (
            "[proteinmpnn-opt] NOTE designs per target requested=6 produced=4 (--num_seq_per_target is rounded down "
            "to a multiple of --batch_size, which is 4)"
        )
        for mode in ("off", "exact"):
            stack.reset_for_tests()
            out = os.path.join(self.tmp, "out_note_" + mode)
            ctx = stub_stage_patch() if mode == "exact" else contextlib.nullcontext()
            with ctx:
                rc, _, se = _run(
                    [
                        "design", "--mode", mode, "--input", self.pdbs, "--out", out, "--seed", "3",
                        "--num_seq_per_target", "6", "--batch_size", "4",
                    ]
                )
            self.assertEqual(rc, 0, se)
            self.assertEqual(se.count(note), 1, se)
            self.assertLess(se.index("] NOTE "), se.index("] CMD "))
            man = manifest.read(out)
            self.assertEqual(
                (man["designs_per_target"], man["notes"]),
                ({"requested": 6, "batch_size": 4, "produced": 4}, [note[len("[proteinmpnn-opt] NOTE ") :]]),
            )
            stack.reset_for_tests()
            with ctx if mode == "off" else stub_stage_patch():
                rc, _, se = _run(
                    [
                        "design", "--mode", mode, "--input", self.pdbs, "--out", out + "_whole", "--seed", "3",
                        "--num_seq_per_target", "8", "--batch_size", "4",
                    ]
                )
            self.assertEqual(rc, 0, se)
            self.assertNotIn("] NOTE ", se)
            self.assertEqual(manifest.read(out + "_whole")["notes"], [])
        one = os.path.join(self.tmp, "lone.pdb")
        open(one, "w").write("ATOM\n")
        chains = os.path.join(self.tmp, "chains.jsonl")
        open(chains, "w").write('{"lone": [["A"], ["B"]]}\n')
        for mode in ("off", "exact"):
            stack.reset_for_tests()
            out = os.path.join(self.tmp, "out_lone_" + mode)
            with stub_stage_patch() if mode == "exact" else contextlib.nullcontext():
                rc, _, se = _run(
                    ["design", "--mode", mode, "--input", one, "--out", out, "--seed", "3", "--chain_id_jsonl", chains]
                )
            self.assertEqual(rc, 0, se)
            self.assertEqual(
                se.count(
                    f"[proteinmpnn-opt] NOTE --chain_id_jsonl {chains} is ignored for a single PDB file. Use "
                    "--pdb_path_chains to choose the chains to design; without it, all chains are designed"
                ),
                1,
                se,
            )

    def test_probe_fail_runs_without_the_lever(self):
        out = os.path.join(self.tmp, "out_probe_fail")
        argv = [
            "design", "--mode", "exact", "--variant", "soluble", "--input", self.pdbs, "--out", out, "--seed", "11",
        ] + KIT
        for extra in ([], ["--allow-partial"]):
            stack.reset_for_tests()
            with stub_stage_patch(), mock.patch.dict(
                os.environ, {"STUB_CUDA": "1", "STUB_PROBE": "FAIL"}
            ), mock.patch.object(stack, "gpu_info", return_value=H100):
                rc, so, se = _run(argv + extra)
            self.assertEqual(rc, 0, se)
            self.assertNotIn(" partial=", se)
            self.assertNotIn("PARTIAL allowed", se)
            self.assertNotIn("NOT ACTIVE: partial", se)
            man = manifest.read(out)
            self.assertEqual(
                (man["exit_code"], man["active"], man["partial"], man["gated"]),
                (0, True, [], {"hybrid_gemm": "hybrid_gemm probe: FAIL"}),
            )
            self.assertEqual(
                (man["probe"]["requested"], man["probe"]["verdict"], man["probe"]["worker"]["verdict"]),
                (True, "FAIL", "PROBE FAIL -> (stub)"),
            )
            self.assertEqual((man["levers_fallback"], man["outputs"]["counts"]), (["hybrid_gemm"], {"seqs": 2}))
            self.assertNotIn("probe=PASS", se)
            self.assertEqual(se.count("probe=FAIL"), 1)
            shutil.rmtree(out)
        stack.reset_for_tests()
        with stub_stage_patch(), mock.patch.dict(os.environ, {"STUB_CUDA": "1"}), mock.patch.object(
            stack, "gpu_info", return_value=H100
        ):
            rc, so, se = _run(
                [
                    "design", "--mode", "exact", "--variant", "soluble", "--input", self.pdbs,
                    "--out", out + "_pass", "--seed", "11",
                ]
                + KIT
            )
        self.assertEqual(rc, 0, se)
        man = manifest.read(out + "_pass")
        self.assertIn("hybrid_gemm", man["levers_applied"])
        self.assertEqual(man["partial"], [])
        self.assertEqual(man["gated"], {})
        self.assertEqual(man["probe"]["verdict"], "PASS")
        self.assertRegex(
            se,
            r"EXIT pid=\d+ mode=exact variant=soluble route=worker rc=0 inputs=2 n_seqs=2 wall_s=[0-9.]+ probe=PASS exit=0",
        )
        stack.reset_for_tests()
        with stub_stage_patch(), mock.patch.dict(
            os.environ, {"STUB_CUDA": "1", "STUB_PROBE": "FAIL"}
        ), mock.patch.object(stack, "gpu_info", return_value=H100):
            # With hybrid_gemm opted out, the mode runs even if its probe would fail.
            rc, so, se = _run(argv + ["--hybrid_gemm", "0"])
        self.assertEqual(rc, 0, se)
        man = manifest.read(out)
        self.assertEqual(
            (man["opted_out"], man["partial"], man["gated"], man["probe"]["requested"]),
            (["hybrid_gemm"], [], {}, False),
        )
        self.assertNotIn("hybrid_gemm", man["levers_applied"])
        self.assertNotIn("--hybrid_gemm", json.load(open(os.path.join(out, "stub_seen.json")))["flags"])
        self.assertIn(" opted_out=hybrid_gemm", se)
        self.assertRegex(
            se, r"EXIT pid=\d+ mode=exact variant=soluble route=worker rc=0 inputs=2 n_seqs=2 wall_s=[0-9.]+ exit=0"
        )
        self.assertNotIn(" probe=", se.splitlines()[-1])

    def _stub_stage(self):
        return stub_stage_patch()

    def _design(self, out, *more, env=None):
        stack.reset_for_tests()
        with mock.patch.dict(os.environ, {"STUB_CUDA": "1", **(env or {})}), self._stub_stage():
            return _run(
                [
                    "design", "--mode", "exact", "--variant", "soluble", "--input", self.pdbs, "--out", out,
                    "--seed", "11", *KIT, *more,
                ]
            )

    def test_status_lines_are_printed_only_in_verbose_mode(self):
        for verbose in ("", "1"):
            os.environ["MODEL_OPT_VERBOSE"] = verbose
            out = tempfile.mkdtemp(dir=self.tmp)
            with mock.patch.object(stack, "gpu_info", return_value=H100):
                runs = [
                    _run(["check", "--mode", "exact"]),
                    _run(["design", "--mode", "off", "--input", self.pdbs, "--out", out, "--seed", "11"]),
                    self._design(out),
                ]
            log = "".join(so + se for _, so, se in runs)
            self.assertEqual([rc for rc, _, _ in runs], [0, 0, 0], log)
            for always in (
                "] DRY-RUN mode=exact ",
                "] NOT ACTIVE: mode off ",
                "] ACTIVE mode=exact ",
                " levers=",
                " stock_args=",
                "] Finished ",
            ):
                self.assertIn(always, log)
            for status in (
                "] CMD ",
                "] ENV-CLEAN ",
                "] EXIT ",
                "fused_draw: PROBE PASS",
                "hybrid_gemm: PROBE PASS",
                '"hybrid_gemm_probe"',
            ):
                self.assertEqual(status in log, bool(verbose), (status, log))
            kit = manifest.read(out)["kit"]
            self.assertIn("hybrid_gemm_probe", kit["worker_record"])
            self.assertIn("probe", kit["lines"])

    def test_problems_are_printed_without_verbose_mode(self):
        del os.environ["MODEL_OPT_VERBOSE"]
        for options, env, code, words in (
            ([], {"STUB_PROBE": "FAIL"}, 0, "hybrid_gemm: PROBE FAIL"),
            ([], {"STUB_OOM": "1"}, 0, "NOT ACTIVE: exact mode ran out of GPU memory"),
            (["--allow-partial"], {"STUB_DROP": "chunk_gemm"}, 0, "PARTIAL allowed: chunk_gemm"),
            (["--pssm_jsonl", "missing.jsonl"], {}, 0, "WARNING: --pssm_jsonl is ignored"),
            ([], {"STUB_SHORT": "1"}, 1, "ERROR: results are missing for 1 of 2 backbone(s)"),
            ([], {"STUB_EXIT": "7"}, 1, "ERROR: the design process (mpnn_worker2_lowmem.py) failed with exit code 7"),
            ([], {"STUB_NO_RECORD": "1"}, 3, "ERROR: the design process ended without reporting"),
            ([], {"STUB_DROP": "chunk_gemm"}, 3, "] NOT ACTIVE: "),
            ([], {"STUB_TRITON": "0"}, 0, "] WARNING: exact mode failed a startup test"),
            (["--backbone_noise", "0.2"], {}, 0, "] WARNING: exact mode can't speed up --backbone_noise"),
        ):
            with mock.patch.object(stack, "gpu_info", return_value=H100):
                rc, so, se = self._design(tempfile.mkdtemp(dir=self.tmp), *options, env=env)
            self.assertEqual(rc, code, (options, env, se))
            self.assertIn(words, so + se)
        with mock.patch.object(stack, "users_code", return_value=[os.path.join(self.mpnn, "protein_mpnn_run.py")]):
            rc, _, se = self._design(tempfile.mkdtemp(dir=self.tmp))
        self.assertEqual(rc, 0, se)
        self.assertIn("Running your clone's script instead", se)

    def test_an_unusable_gpu_warns_and_fails_only_warm(self):
        on_cpu = {"STUB_DROP": "graph_rng,single_graph,fused_draw"}
        with mock.patch.object(stack, "gpu_info", return_value=H100):
            rc, _, se = self._design(os.path.join(self.tmp, "out_cpu"), env=on_cpu)
            self.assertEqual(rc, 0, se)
            self.assertIn("] WARNING: PyTorch can't use the GPU", se)
            self.assertNotIn("NOT ACTIVE", se)
            rc, _, se = self._design(os.path.join(self.tmp, "out_cpu_short"), env={**on_cpu, "STUB_SHORT": "1"})
            self.assertEqual(rc, report.EXIT_FAIL, se)
            stack.reset_for_tests()
            with stub_stage_patch(), mock.patch.dict(os.environ, on_cpu), mock.patch.object(
                cli.warm, "example_input", return_value=self.pdbs
            ):
                self.assertEqual(_run(["warm", "--mode", "exact"])[0], report.EXIT_NOT_ACTIVE)

    def test_a_lever_the_worker_ran_without_is_partial_by_name(self):
        out = os.path.join(self.tmp, "out_drop")
        with mock.patch.object(stack, "gpu_info", return_value=H100):
            rc, _, se = self._design(out, env={"STUB_DROP": "chunk_gemm"})
            self.assertEqual(rc, report.EXIT_NOT_ACTIVE, se)
            man = manifest.read(out)
            self.assertEqual(
                (man["partial"], man["levers_unavailable"], man["levers_fallback"]),
                (["chunk_gemm"], [], ["chunk_gemm"]),
            )
            self.assertIn("some optimizations did not run: chunk_gemm", man["reason"])
            self.assertIn(" partial=chunk_gemm exit=3", se)
            self.assertIn(
                f"[proteinmpnn-opt] {report.PARTIAL_HEAD}chunk_gemm: requested but did not run "
                f"(mode=exact variant=soluble){report.PARTIAL_TAIL}\n",
                se,
            )
            shutil.rmtree(out)
            rc, _, se = self._design(out, "--allow-partial", env={"STUB_DROP": "chunk_gemm"})
            self.assertEqual(rc, 0, se)
            man = manifest.read(out)
            self.assertEqual((man["exit_code"], man["partial"], man["allow_partial"]), (0, ["chunk_gemm"], True))
            shutil.rmtree(out)
            rc, _, se = self._design(out)
            self.assertEqual(rc, 0, se)
            self.assertNotIn("partial", se)
            man = manifest.read(out)
            self.assertEqual(
                (man["partial"], man["levers_fallback"], man["levers_unobserved"]), ([], [], ["sort_by_length"])
            )

    def test_the_worker_starts_beside_the_parse_step(self):
        out = os.path.join(self.tmp, "out_beside")
        with mock.patch.object(stack, "gpu_info", return_value=H100):
            rc, _, se = self._design(out)
            self.assertEqual(rc, 0, se)
            cmds = [l for l in se.splitlines() if l.startswith("[proteinmpnn-opt] CMD route=kit")]
            self.assertEqual(len(cmds), 2)
            self.assertIn("fast_parse.py", cmds[0])
            self.assertIn("mpnn_worker2_lowmem.py", cmds[1])
            self.assertIn("--inputs_ready", cmds[1])
            seen = json.load(open(os.path.join(out, "stub_seen.json")))
            self.assertTrue(seen["flags"]["--inputs_ready"].endswith("/" + kit_run.INPUTS_READY))
            self.assertEqual(
                sorted(os.listdir(os.path.join(out, "seqs"))),
                sorted(n[:-4] + ".fa" for n in os.listdir(self.pdbs) if n.endswith(".pdb")),
            )

    def test_no_worker_record_is_missing_evidence_not_partial(self):
        out = os.path.join(self.tmp, "out_norec")
        with mock.patch.object(stack, "gpu_info", return_value=H100):
            rc, _, se = self._design(out, "--allow-partial", env={"STUB_NO_RECORD": "1"})
        # Without the worker's record the optimizations can't be confirmed, even with `--allow-partial`.
        self.assertEqual(rc, report.EXIT_NOT_ACTIVE, se)
        man = manifest.read(out)
        self.assertEqual(man["partial"], [])
        self.assertTrue(man["partial_detection"].startswith("none ("))
        self.assertIn("ended without reporting which optimizations ran", man["reason"])

    def test_stock_runs_after_a_worker_out_of_memory(self):
        out = os.path.join(self.tmp, "out_oom")
        with mock.patch.object(stack, "gpu_info", return_value=H100):
            rc, so, se = self._design(out, env={"STUB_OOM": "1"})
        self.assertEqual(rc, 0, se)
        self.assertIn("torch.OutOfMemoryError: CUDA out of memory (mock)", se)
        self.assertIn("NOT ACTIVE: exact mode ran out of GPU memory", se)
        man = manifest.read(out)
        self.assertEqual((man["exit_code"], man["outputs"]["counts"]["seqs"], man["active"]), (0, 2, False))
        self.assertRegex(se, r"EXIT pid=\d+ .* route=stock rc=0 .*exit=0")

    def test_outputs_short_of_the_inputs_are_incomplete(self):
        out = os.path.join(self.tmp, "out_short")
        with mock.patch.object(stack, "gpu_info", return_value=H100):
            rc, _, se = self._design(out, env={"STUB_SHORT": "1"})
        self.assertEqual(rc, report.EXIT_FAIL, se)
        man = manifest.read(out)
        self.assertEqual((man["incomplete"], man["partial"], man["active"]), ("1/2", [], True))
        self.assertRegex(se, r"EXIT pid=\d+ .* rc=0 inputs=2 n_seqs=1 wall_s=[0-9.]+ probe=PASS incomplete=1/2 exit=1")

    def test_warm_follows_design(self):
        from proteinmpnn_opt import warm

        seen = []

        def fake_design(argv, echo=True):
            seen.append(list(argv))
            self.assertTrue(echo)
            os.makedirs(os.path.join(argv[argv.index("--out") + 1], "seqs"), exist_ok=True)
            return report.EXIT_NOT_ACTIVE if "--allow-partial" not in argv and "--hybrid_gemm" not in argv else 0

        with mock.patch.object(warm, "example_input", return_value=self.pdbs), mock.patch.object(
            cli, "cmd_design", fake_design
        ):
            self.assertEqual(_run(["warm", "--mode", "exact", "--variant", "soluble"])[0], report.EXIT_NOT_ACTIVE)
            self.assertNotIn("--allow-partial", seen[-1])
            self.assertNotIn("--hybrid_gemm", seen[-1])
            self.assertEqual(seen[-1][seen[-1].index("--out") + 2 :], warm.WARM_STOCK_ARGS)
            rc, out, _ = _run(["warm", "--mode", "exact", "--variant", "soluble", "--allow-partial"])
            self.assertIn("--allow-partial", seen[-1])
            self.assertEqual(rc, report.EXIT_FAIL)
            _run(["warm", "--mode", "exact", "--variant", "soluble", "--hybrid_gemm", "0"])
            i = seen[-1].index("--hybrid_gemm")
            self.assertEqual(seen[-1][i : i + 2], ["--hybrid_gemm", "0"])

    def test_exact_refuses_lever_tokens_before_anything_is_staged(self):
        out = os.path.join(self.tmp, "out_l")
        rc, _, se = _run(
            [
                "design", "--mode", "exact", "--input", self.pdbs, "--out", out, "--seed", "11", *KIT,
                "--chunk_gemm", "--bb_batch", "32",
            ]
        )
        self.assertEqual(rc, report.EXIT_USAGE)
        self.assertIn("--chunk_gemm is set automatically by --mode exact", se)
        self.assertFalse(os.path.exists(os.path.join(out, "_stage")))
        self.assertFalse(os.path.exists(os.path.join(out, "stub_seen.json")))
        for extra in (["--frobnicate"], ["--jsonl_path", "x"], ["--", "--max_length", "5"]):
            rc, _, se = _run(
                ["design", "--mode", "exact", "--input", self.pdbs, "--out", out, "--seed", "11", *KIT] + extra
            )
            self.assertEqual(rc, report.EXIT_USAGE, extra)
            self.assertIn(extra[0], se)
            self.assertFalse(os.path.exists(out))

    def test_exact_passes_a_stock_option_the_worker_takes_and_reports_it(self):
        out = os.path.join(self.tmp, "out_e")
        real_stage = kit_run._stage.stage_base

        def stub_stage(stage_dir):
            paths = real_stage(stage_dir)
            open(paths["worker"], "w").write(STUB_WORKER)
            open(paths["worker_lowmem"], "w").write(STUB_WORKER)
            open(paths["fast_parse"], "w").write(STUB_PARSER)
            return paths

        os.environ[stack.ENV_ALLOW_PARTIAL] = "1"
        with mock.patch.object(kit_run._stage, "stage_base", stub_stage):
            rc, _, se = _run(
                [
                    "design", "--mode", "exact", "--input", self.pdbs, "--out", out, "--seed", "11",
                    "--max_length", "500", *KIT,
                ]
            )
        self.assertEqual(rc, 0, se)
        self.assertRegex(
            se,
            r"\[proteinmpnn-opt\] ACTIVE mode=exact variant=vanilla .* partial=graph_rng,single_graph,fused_draw allow_partial=yes stock_args=--seed 11 --max_length 500 --save_score 1 --save_probs 1\n",
        )
        f = json.load(open(os.path.join(out, "stub_seen.json")))["flags"]
        self.assertEqual(f["--max_length"], "500")
        self.assertEqual((f["--mode"], f["--bb_batch"], f.get("--x_all")), ("stream", "16", True))
        man = manifest.read(out)
        self.assertEqual(man["stock_args"], ["--seed", "11", "--max_length", "500"] + KIT)
        self.assertEqual(man["activation_report"]["stock_args"], man["stock_args"])
        self.assertTrue(man["allow_partial"])
        self.assertEqual(man["env"][stack.ENV_ALLOW_PARTIAL], "1")
        self.assertNotIn(stack.ENV_ALLOW_PARTIAL, json.load(open(os.path.join(out, "stub_seen.json")))["env"])
        self.assertNotIn("sha256", man["inputs"])
        self.assertEqual((man["inputs"]["parser"], man["inputs"]["n_items"]), ("kit", 2))
        self.assertIsInstance(man["numpy"], str)
        self.assertIn("torch", man)

    def test_upstreams_own_input_and_output_names_run_as_given(self):
        out = os.path.join(self.tmp, "out_names")
        parsed = os.path.join(self.tmp, "given.jsonl")
        with open(parsed, "w") as fh:
            for n in ("a1", "b2"):
                fh.write(json.dumps({"name": n, "seq": "ACD", "seq_chain_A": "ACD", "num_of_chains": 1}) + "\n")
        rc, _, se = _run(["design", "--mode", "off", "--jsonl_path", parsed, "--out_folder", out, "--seed", "7"])
        self.assertEqual(rc, 0, se)
        argv = json.load(open(os.path.join(out, "stub_seen.json")))["argv"]
        self.assertEqual(
            [a for a in argv if a.startswith("--")],
            ["--jsonl_path", "--out_folder", "--path_to_model_weights", "--seed"],
        )
        self.assertEqual((argv[argv.index("--jsonl_path") + 1], argv[argv.index("--out_folder") + 1]), (parsed, out))
        self.assertEqual(manifest.read(out)["inputs"]["parser"], None)
        one = os.path.join(self.tmp, "one_given.pdb")
        open(one, "w").write("ATOM\n")
        out1 = os.path.join(self.tmp, "out_pdb")
        rc, _, se = _run(
            [
                "design", "--mode", "off", "--pdb_path", one, "--out_folder", out1, "--seed", "3",
                "--pdb_path_chains", "A",
            ]
            + KIT
        )
        self.assertEqual(rc, 0, se)
        argv = json.load(open(os.path.join(out1, "stub_seen.json")))["argv"]
        self.assertEqual(argv[argv.index("--pdb_path") + 1], one)
        self.assertEqual(argv[argv.index("--pdb_path_chains") + 1], "A")
        self.assertEqual(
            [a for a in argv if a.startswith("--")],
            [
                "--pdb_path",
                "--out_folder",
                "--path_to_model_weights",
                "--seed",
                "--pdb_path_chains",
                "--save_score",
                "--save_probs",
            ],
        )
        shutil.rmtree(out1)
        stack.reset_for_tests()
        os.environ[stack.ENV_ALLOW_PARTIAL] = "1"
        with stub_stage_patch():
            rc, _, se = _run(
                [
                    "design", "--mode", "exact", "--pdb_path", one, "--out_folder", out1, "--seed", "3",
                    "--pdb_path_chains", "A",
                ]
                + KIT
            )
        self.assertEqual(rc, 0, se)
        self.assertEqual(json.load(open(os.path.join(out1, "stub_seen.json")))["chains"], {"one_given": [["A"], ["B"]]})
        rc, _, se = _run(["design", "--mode", "off", "--pdb_path", parsed, "--out_folder", out1])
        self.assertEqual(rc, report.EXIT_USAGE)
        self.assertIn("is not a PDB file. Use --jsonl_path for a parsed .jsonl file", se)

    def test_bb_batch_is_the_worker_lines_backbone_batch(self):
        out = os.path.join(self.tmp, "out_bb")
        real_stage = kit_run._stage.stage_base

        def stub_stage(stage_dir):
            paths = real_stage(stage_dir)
            open(paths["worker"], "w").write(STUB_WORKER)
            open(paths["worker_lowmem"], "w").write(STUB_WORKER)
            open(paths["fast_parse"], "w").write(STUB_PARSER)
            return paths

        os.environ[stack.ENV_ALLOW_PARTIAL] = "1"
        with mock.patch.object(kit_run._stage, "stage_base", side_effect=stub_stage):
            rc, _, se = _run(
                ["design", "--mode", "exact", "--bb_batch", "4", "--input", self.pdbs, "--out", out, "--seed", "11"]
                + KIT
            )
        self.assertEqual(rc, 0, se)
        self.assertRegex(se, r"\[proteinmpnn-opt\] ACTIVE mode=exact variant=vanilla .*levers=\S*,bb_batch=4 ")
        f = json.load(open(os.path.join(out, "stub_seen.json")))["flags"]
        self.assertEqual((f["--mode"], f["--bb_batch"], f.get("--x_all")), ("stream", "4", True))
        man = manifest.read(out)
        self.assertEqual(man["activation_report"]["bb_batch"], 4)
        self.assertIn("--bb_batch 4", " ".join(man["activation_report"]["flags"]))
        self.assertNotIn("--bb_batch", man["stock_args"])
        rc, _, se = _run(
            ["design", "--mode", "off", "--bb_batch", "4", "--input", self.pdbs, "--out", out + "_off", "--seed", "11"]
        )
        self.assertEqual(rc, report.EXIT_USAGE)
        self.assertIn("--bb_batch 4 can't be used with --mode off, which runs one backbone at a time", se)
        self.assertFalse(os.path.exists(out + "_off"))
        for bad in ("0", "-2", "x", "1.5"):
            err = io.StringIO()
            with self.assertRaises(SystemExit) as cm, contextlib.redirect_stderr(err), contextlib.redirect_stdout(
                io.StringIO()
            ):
                cli.main(["check", "--mode", "exact", "--bb_batch", bad])
            self.assertEqual(cm.exception.code, report.EXIT_USAGE, bad)
            self.assertIn("--bb_batch", err.getvalue())
        rc, _, se = _run(["check", "--mode", "exact", "--variant", "soluble", "--bb_batch", "1"])
        self.assertIn("[proteinmpnn-opt] DRY-RUN mode=exact variant=soluble route=worker proteinmpnn=8907e667", se)
        self.assertIn(",bb_batch=1 probe=", se)

    def test_off_serves_every_stock_option_verbatim(self):
        out = os.path.join(self.tmp, "out_o")
        rc, _, se = _run(["design", "--mode", "off", "--input", self.pdbs, "--out", out, "--out_folder", "x"])
        self.assertEqual(rc, report.EXIT_USAGE)
        self.assertIn("--out_folder and --out can't be used together. Use only one of them", se)
        rc, _, se = _run(["design", "--mode", "off", "--out", out, "--seed", "1"])
        self.assertEqual(rc, report.EXIT_USAGE)
        self.assertIn("design needs an input. Use --pdb_path for a PDB file, --jsonl_path for a parsed .jsonl file", se)
        rc, _, se = _run(["design", "--mode", "off", "--jsonl_path", self.pdbs, "--out_folder", out])
        self.assertEqual(rc, report.EXIT_USAGE)
        self.assertIn("is not a parsed .jsonl file. Use --input for a folder of PDB files", se)
        rc, _, se = _run(["design", "--mode", "off", "--input", self.pdbs, "--out", out, "--x_all"])
        self.assertEqual(rc, report.EXIT_USAGE)
        self.assertIn("is set automatically", se)
        self.assertFalse(os.path.exists(out))
        given = [
            "--suppress_print", "1", "--seed", "0", "--ca_only", "--sampling_temp", "0.1 0.2",
            "--num_seq_per_target", "3", "--save_score", "0",
        ]
        rc, _, se = _run(["design", "--mode", "off", "--input", self.pdbs, "--out", out] + given)
        self.assertEqual(rc, 0, se)
        self.assertIn(
            "NOT ACTIVE: mode off runs the original ProteinMPNN (mode=off variant=vanilla) "
            "stock_args=--suppress_print 1 --seed 0 --ca_only --sampling_temp 0.1 0.2 "
            "--num_seq_per_target 3 --save_score 0\n",
            se,
        )
        argv = json.load(open(os.path.join(out, "stub_seen.json")))["argv"]
        self.assertEqual(argv[argv.index("--path_to_model_weights") + 2 :], given)
        self.assertEqual(manifest.read(out)["stock_args"], given)
        out2 = os.path.join(self.tmp, "out_o2")
        rc, _, se = _run(["design", "--mode", "off", "--variant", "vanilla", "--input", self.pdbs, "--out", out2])
        self.assertEqual(rc, 0, se)
        argv = json.load(open(os.path.join(out2, "stub_seen.json")))["argv"]
        self.assertEqual(
            [a for a in argv if a.startswith("--")], ["--jsonl_path", "--out_folder", "--path_to_model_weights"]
        )
        self.assertEqual(
            argv[argv.index("--path_to_model_weights") + 1], os.path.join(self.mpnn, "vanilla_model_weights")
        )
        self.assertEqual(manifest.read(out2)["stock_args"], [])
        self.assertNotIn(" stock_args=", se)
        out3 = os.path.join(self.tmp, "out_o3")
        rc, _, se = _run(
            [
                "design", "--mode", "off", "--variant", "vanilla", "--det", "1", "--input", self.pdbs, "--out", out3,
                "--use_soluble_model", "--seed", "5",
            ]
        )
        self.assertEqual(rc, 0, se)
        argv = json.load(open(os.path.join(out3, "stub_seen.json")))["argv"]
        self.assertEqual(
            [a for a in argv if a.startswith("--")],
            ["--jsonl_path", "--out_folder", "--path_to_model_weights", "--use_soluble_model", "--seed"],
        )
        self.assertIn(os.path.join(self.mpnn, "soluble_model_weights"), argv)
        self.assertNotIn("--det", argv)
        self.assertEqual(manifest.read(out3)["stock_args"], ["--use_soluble_model", "--seed", "5"])


class TestWeightsRule(Base):
    """Tests for running with a user's own weights file."""

    def setUp(self):
        super().setUp()
        self.p_pins.stop()
        self.p_pins = mock.patch.object(stack, "check_pins", side_effect=weights_rule_pins)
        self.p_pins.start()
        self.wdir = os.path.join(self.mpnn, "vanilla_model_weights")
        os.makedirs(self.wdir, exist_ok=True)
        self.ckpt = os.path.join(self.wdir, "my_model.pt")
        open(self.ckpt, "wb").write(b"another checkpoint: not the repository bytes")
        open(os.path.join(self.wdir, "v_48_020.pt"), "wb").write(b"stub repository weights")
        self.sha = sha256_file(self.ckpt)
        self.not_pinned = (
            f"[proteinmpnn-opt] weights sha256={self.sha[:12]} NOT PINNED: these are not the tested weights listed in "
            "stock/PINS.json. Using them anyway\n"
        )

    def test_exact_runs_a_second_weight_file_not_pinned(self):
        out = os.path.join(self.tmp, "out_custom")
        with mock.patch.object(stack, "gpu_info", return_value=H100), mock.patch.dict(
            os.environ, {"STUB_CUDA": "1"}
        ), stub_stage_patch():
            rc, _, se = _run(
                [
                    "design", "--mode", "exact", "--variant", "vanilla", "--model_name", "my_model",
                    "--input", self.pdbs, "--out", out, "--seed", "11",
                ]
                + KIT
            )
        self.assertEqual(rc, 0, se)
        self.assertIn("[proteinmpnn-opt] ACTIVE mode=exact variant=vanilla proteinmpnn=8907e667 ", se)
        self.assertIn(self.not_pinned, se)
        self.assertEqual(se.count("NOT PINNED"), 1)
        self.assertLess(se.index("] ACTIVE "), se.index("NOT PINNED"))
        self.assertNotIn("NOT ACTIVE", se)
        f = json.load(open(os.path.join(out, "stub_seen.json")))["flags"]
        self.assertEqual((f["--path_to_model_weights"], f["--model_name"]), (self.wdir, "my_model"))
        man = manifest.read(out)
        self.assertEqual(
            man["pins"]["detail"]["weights"],
            {
                "file": self.ckpt,
                "sha256": self.sha,
                "pinned": None,
                "verdict": "not_pinned",
                "line": self.not_pinned[len("[proteinmpnn-opt] ") : -1],
            },
        )
        self.assertEqual(
            (man["exit_code"], man["active"], man["stock_args"][:2], man["pins"]["pinned"]),
            (0, True, ["--model_name", "my_model"], True),
        )
        self.assertEqual(man["activation_report"]["weights"], man["pins"]["detail"]["weights"])

    def test_off_runs_it_too(self):
        out = os.path.join(self.tmp, "out_custom_off")
        rc, _, se = _run(
            [
                "design", "--mode", "off", "--variant", "vanilla", "--model_name", "my_model",
                "--input", self.pdbs, "--out", out,
            ]
        )
        self.assertEqual(rc, 0, se)
        self.assertIn(
            "[proteinmpnn-opt] NOT ACTIVE: mode off runs the original ProteinMPNN (mode=off variant=vanilla) "
            "stock_args=--model_name my_model\n" + self.not_pinned,
            se,
        )
        argv = json.load(open(os.path.join(out, "stub_seen.json")))["argv"]
        self.assertEqual(
            (argv[argv.index("--path_to_model_weights") + 1], argv[argv.index("--model_name") + 1]),
            (self.wdir, "my_model"),
        )
        man = manifest.read(out)
        self.assertEqual(
            (man["pins"]["detail"]["weights"]["verdict"], man["pins"]["detail"]["weights"]["sha256"], man["exit_code"]),
            ("not_pinned", self.sha, 0),
        )

    def test_a_checkpoint_outside_the_checkout_runs_on_both_routes(self):
        mine = os.path.join(self.tmp, "my_weights")
        os.makedirs(mine)
        own = os.path.join(mine, "only_here.pt")
        open(own, "wb").write(b"other bytes")
        for mode, extra in (("off", []), ("exact", ["--seed", "11"] + KIT)):
            out = os.path.join(self.tmp, f"out_custom2_{mode}")
            stack.reset_for_tests()
            with mock.patch.object(stack, "gpu_info", return_value=H100), mock.patch.dict(
                os.environ, {"STUB_CUDA": "1"}
            ), stub_stage_patch():
                rc, _, se = _run(
                    [
                        "design", "--mode", mode, "--variant", "vanilla", "--input", self.pdbs, "--out", out,
                        "--path_to_model_weights", mine, "--model_name", "only_here",
                    ]
                    + extra
                )
            self.assertEqual(rc, 0, (mode, se))
            self.assertNotIn("NOT ACTIVE: setup check failed", se)
            self.assertIn(f"[proteinmpnn-opt] weights sha256={sha256_file(own)[:12]} NOT PINNED", se)
            self.assertEqual(manifest.read(out)["pins"]["detail"]["weights"]["file"], own)

    def test_the_pinned_digest_is_named_as_pinned(self):
        vanilla = check_pins.load_pins()["weights"]["vanilla"]["sha256"]
        with mock.patch.object(stack, "gpu_info", return_value=H100), mock.patch.object(
            check_pins, "sha256", return_value=vanilla
        ):
            rc, _, se = _run(["check", "--mode", "exact", "--variant", "vanilla"])
        self.assertEqual(rc, 0, se)
        self.assertIn("[proteinmpnn-opt] weights=vanilla_model_weights/v_48_020.pt sha256=c9cb4a671d79 (pinned)\n", se)
        self.assertNotIn("NOT PINNED", se)

    def test_an_absent_weights_file_is_refused_by_name(self):
        out = os.path.join(self.tmp, "out_absent")
        absent = os.path.join(self.wdir, "no_such.pt")
        for mode in ("exact", "off"):
            stack.reset_for_tests()
            rc, _, se = _run(
                [
                    "design", "--mode", mode, "--variant", "vanilla", "--model_name", "no_such", "--input", self.pdbs,
                    "--out", out, "--seed", "11",
                ]
                + KIT
            )
            self.assertEqual(rc, report.EXIT_NOT_ACTIVE, (mode, se))
            self.assertIn(f"setup check failed: weights file not found: {absent}", se)
            self.assertNotIn("NOT PINNED", se)
            self.assertIn("the run did not start", se)
            self.assertFalse(os.path.exists(os.path.join(out, "stub_seen.json")))

    def test_upstreams_weights_selectors_pass_through(self):
        """Check that upstream's weights options pick the directory as in protein_mpnn_run.py:35-47."""
        out = os.path.join(self.tmp, "out_mn")
        other = os.path.join(self.tmp, "my_weights")
        os.makedirs(other)
        open(os.path.join(other, "v_48_020.pt"), "wb").write(b"my own weights")
        with mock.patch.object(stack, "gpu_info", return_value=H100), mock.patch.dict(
            os.environ, {"STUB_CUDA": "1"}
        ), stub_stage_patch():
            rc, _, se = _run(
                [
                    "design", "--mode", "exact", "--variant", "vanilla", "--input", self.pdbs, "--out", out,
                    "--path_to_model_weights", other, "--seed", "11",
                ]
                + KIT
            )
        self.assertEqual(rc, 0, se)
        f = json.load(open(os.path.join(out, "stub_seen.json")))["flags"]
        self.assertEqual(f["--path_to_model_weights"], other)
        self.assertEqual(list(f).count("--path_to_model_weights"), 1)
        self.assertIn(" stock_args=--path_to_model_weights ", se)
        w = manifest.read(out)["pins"]["detail"]["weights"]
        self.assertEqual(
            (w["file"], w["sha256"]),
            (os.path.join(other, "v_48_020.pt"), sha256_file(os.path.join(other, "v_48_020.pt"))),
        )
        shutil.rmtree(out)
        stack.reset_for_tests()
        os.makedirs(os.path.join(self.mpnn, "soluble_model_weights"), exist_ok=True)
        open(os.path.join(self.mpnn, "soluble_model_weights", "v_48_020.pt"), "wb").write(b"s")
        with mock.patch.object(stack, "gpu_info", return_value=H100), mock.patch.dict(
            os.environ, {"STUB_CUDA": "1"}
        ), stub_stage_patch():
            rc, _, se = _run(
                [
                    "design", "--mode", "exact", "--variant", "vanilla", "--input", self.pdbs, "--out", out,
                    "--use_soluble_model", "--seed", "11",
                ]
                + KIT
            )
        self.assertEqual(rc, 0, se)
        f = json.load(open(os.path.join(out, "stub_seen.json")))["flags"]
        self.assertEqual(f["--path_to_model_weights"], os.path.join(self.mpnn, "soluble_model_weights"))
        self.assertNotIn("--use_soluble_model", f)
        self.assertEqual(
            manifest.read(out)["pins"]["detail"]["weights"]["file"],
            os.path.join(self.mpnn, "soluble_model_weights", "v_48_020.pt"),
        )


class TestRunSh(Base):
    def setUp(self):
        super().setUp()
        self.tree = stack.tree_home()
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            [os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))]
            + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
        )
        env["PATH"] = os.pathsep.join([os.path.dirname(sys.executable), env.get("PATH", "")])
        for k in stack.PACKAGE_ENV + (stack.ENV_TARGET_GPU, stack.ENV_TARGET_GPU_MEM):
            env.pop(k, None)
        self.env = env

    def _sh(self, *args, **envx):
        env = dict(self.env)
        env.update(envx)
        return subprocess.run(
            ["bash", os.path.join(self.tree, "run.sh"), *args], capture_output=True, text=True, env=env, timeout=120
        )

    def test_names_are_the_packages(self):
        r = self._sh("check", "--mode", "turbo")
        self.assertEqual(r.returncode, report.EXIT_USAGE)
        self.assertIn("unknown mode 'turbo'", r.stderr)
        r = self._sh("check", "--variant", "nope")
        self.assertEqual(r.returncode, report.EXIT_USAGE)
        self.assertIn("unknown variant 'nope'", r.stderr)
        r = self._sh("check", "--mode", "off")
        self.assertEqual(r.returncode, report.EXIT_USAGE)
        self.assertIn("Only the design command supports --mode off", r.stderr)
        r = self._sh("frobnicate")
        self.assertEqual(r.returncode, report.EXIT_USAGE)
        r = self._sh("check", "--mode", "fast", "--variant", "vanilla")
        self.assertEqual(r.returncode, report.EXIT_NOT_ACTIVE)
        self.assertIn("fast mode is not available for ProteinMPNN. Use --mode exact", r.stderr)

    def test_disagreement_names_the_source(self):
        r = self._sh("check", "--config", "h100", "--mode", "exact", PROTEINMPNN_OPT="off", MPNN_DIR=self.mpnn)
        self.assertEqual(r.returncode, report.EXIT_USAGE)
        self.assertIn("PROTEINMPNN_OPT=off from the environment", r.stderr)
        r = self._sh(
            "check", "--config", "h100", "--variant", "vanilla", PROTEINMPNN_VARIANT="soluble", MPNN_DIR=self.mpnn
        )
        self.assertEqual(r.returncode, report.EXIT_USAGE)
        self.assertIn("PROTEINMPNN_VARIANT=soluble from the environment", r.stderr)

    def test_check_reaches_the_package(self):
        r = self._sh("check", "--mode", "exact", "--variant", "soluble", MPNN_DIR=self.mpnn)
        self.assertEqual(r.returncode, report.EXIT_NOT_ACTIVE, r.stderr)
        self.assertIn("[proteinmpnn-opt] DRY-RUN mode=exact variant=soluble route=worker", r.stderr)
        self.assertIn("setup check failed", r.stderr)


class TestReportLines(unittest.TestCase):
    def test_cmd_line_quotes_its_arguments(self):
        argv = ["/usr/bin/python", "/out/a b/_stage/stock/protein_mpnn_run.py", "--num_seq_per_target", "8"]
        line = report.cmd_line("stock", "soluble", argv)
        self.assertEqual(
            line,
            "[proteinmpnn-opt] CMD route=stock variant=soluble argv=/usr/bin/python '/out/a "
            "b/_stage/stock/protein_mpnn_run.py' --num_seq_per_target 8",
        )

    def test_probe_word_reads_the_workers_verdict_sentence(self):
        self.assertEqual(
            [
                kit_run.probe_word({"verdict": v})
                for v in (
                    "PROBE PASS -> batched matrix multiplication is enabled",
                    "PROBE FAIL -> batched sampling needs a GPU",
                    "not requested",
                    "",
                    None,
                )
            ]
            + [kit_run.probe_word(None)],
            ["PASS", "FAIL", "not requested", "unobserved", "unobserved", "unobserved"],
        )
