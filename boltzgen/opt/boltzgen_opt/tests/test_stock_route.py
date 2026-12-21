"""Tests that `design --mode off` runs stubbed upstream steps in a clean environment."""

import ast
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

from opt_core import stock_proof

from boltzgen_opt import codes, design, modes, stack, stock_design
from boltzgen_opt.tests import _stubs

SPEC = "entities:\n  - protein:\n      id: B\n      sequence: 60..80\n"
SPEC_MSA = (
    "entities:\n"
    "  - protein:\n"
    "      id: A\n"
    "      sequence: MKTAYIAKQR\n"
    "      msa: ./a.a3m\n"
    "  - protein:\n"
    "      id: B\n"
    "      sequence: 60..80\n"
    "templates:\n"
    "  - cif: ./t.cif\n"
)
CLEAN = "[boltzgen-opt stock] environment proven clean; step={step} seed={seed} config="


class TestStockRoute(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="bgopt_stock_")
        cls.site = _stubs.materialize(cls.tmp)
        cls.spec = os.path.join(cls.tmp, "spec.yaml")
        open(cls.spec, "w").write(SPEC)
        try:  # Upstream steps run without PYTHONPATH, so expose the stubs through a site .pth file.
            cls.pth = _stubs.site_pth(cls.site)
        except RuntimeError as e:
            raise unittest.SkipTest(str(e))

    @classmethod
    def tearDownClass(cls):
        _stubs.remove_site_pth(cls.pth)
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def cli(self, args, **env_more):
        env = _stubs.clean_env(self.site, **env_more)
        r = subprocess.run(
            [sys.executable, "-m", "boltzgen_opt"] + args,
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
            cwd=self.tmp,
        )
        return r.returncode, r.stdout, r.stderr

    def test_design_off_runs_every_step_clean_and_seeded(self):
        out = os.path.join(self.tmp, "off_run")
        rc, so, se = self.cli(
            [
                "design", "--mode", "off", self.spec, "--output", out, "--seed", "7", "--num_designs", "2",
                "--steps", "design", "inverse_folding",
            ],
            BG_GRAPH="graph",
            XA_HOIST="1",
            SZ_TD_CHUNK="8",
            BOLTZGEN_OPT="off",
            BOLTZGEN_CACHE=os.path.join(self.tmp, "hf"),
        )
        self.assertEqual(rc, 0, se)
        pins = stack.pins()["stock_environment"]
        log = open(os.path.join(out, "opt_run.log"), encoding="utf-8").read()
        for i, step in enumerate(("design", "inverse_folding")):
            done = json.load(open(os.path.join(out, step + ".done")))
            self.assertEqual(done["step_env"], step)
            self.assertEqual(done["kit_modules"], [])
            self.assertEqual(done["env_kit"], [])
            self.assertIsNone(done["pythonpath"])
            self.assertEqual(done["seeded"], 7 + i)  # Step i runs with seed + i.
            proof = json.load(open(os.path.join(out, f"stock_env_proof_{step}.json")))
            self.assertTrue(proof["ok"], proof)
            self.assertTrue(
                {
                    "ok", "env_absent", "forbidden_present", "kit_modules_loaded", "kit_dirs_on_path", "autoload_armed",
                    "kit_sitecustomize", "torch_loaded_before_proof", "core_modules_loaded", "no_user_site",
                    "det_exception", "step", "pid",
                }
                <= set(proof),
                sorted(proof),
            )
            self.assertEqual(
                (
                    proof["step"],
                    proof["no_user_site"],
                    proof["forbidden_present"],
                    proof["kit_dirs_on_path"],
                    proof["autoload_armed"],
                    proof["torch_loaded_before_proof"],
                    proof["det_exception"],
                ),
                (step, True, [], [], [], False, None),
            )
            self.assertEqual(
                proof["env_absent"], list(pins["must_be_absent_prefixes"]) + list(pins["must_be_absent_names"])
            )
            self.assertIn(
                CLEAN.format(step=step, seed=7 + i) + os.path.join(out, "config", step + ".yaml") + " absent=", log
            )
        self.assertIn(" kit_modules=none kit_dirs=none no_user_site=True", log)
        self.assertFalse(os.path.exists(os.path.join(out, "folding.done")))
        conf = open(os.path.join(out, "configure_argv.txt")).read().splitlines()
        self.assertEqual(
            conf[0],
            f"configure {self.spec} --output {out} --cache {os.path.join(self.tmp, 'hf')} --num_designs 2 "
            "--steps design inverse_folding",
        )
        self.assertEqual(conf[1], "ENV ")
        man = json.load(open(os.path.join(out, "opt_manifest.json")))
        self.assertEqual(
            (man["mode"], man["form"], man["active"], man["exit_code"], man["seed"], man["command"]),
            ("off", "process", False, 0, 7, "design"),
        )
        self.assertEqual(man["configure"]["cmd"][-5:], ["--num_designs", "2", "--steps", "design", "inverse_folding"])
        # The stubs report no GPU, so upstream disables its kernels.
        self.assertEqual(
            man["configure"]["kernels_resolution"]["line"], "Using kernels: False [device capability: (0, 0)]"
        )
        self.assertEqual(man["boltzgen"]["pin"], "0.3.2")
        self.assertEqual(len(man["activation_report"]["stock_env_proof"]), 2)
        self.assertEqual([s["seed"] for s in man["run"]["steps"]], [7, 8])
        self.assertIn("[boltzgen-opt] NOT ACTIVE: mode off: no optimizations applied", se)
        self.assertEqual(se.count("[boltzgen-opt stock] environment proven clean; "), 2)

    def test_design_off_without_seed_is_upstreams_unseeded_run(self):
        out = os.path.join(self.tmp, "off_unseeded")
        rc, so, se = self.cli(
            [
                "design", "--mode", "off", self.spec, "--output", out, "--num_designs", "2",
                "--steps", "design", "inverse_folding",
            ]
        )
        self.assertEqual(rc, 0, se)
        self.assertNotIn("NOT ACTIVE: mode off requires", se)
        log = open(os.path.join(out, "opt_run.log"), encoding="utf-8").read()
        for step in ("design", "inverse_folding"):
            done = json.load(open(os.path.join(out, step + ".done")))
            self.assertIn(done["seeded"], (None, False), (step, done))
            self.assertIn(CLEAN.format(step=step, seed="none"), log)
            self.assertTrue(json.load(open(os.path.join(out, f"stock_env_proof_{step}.json")))["ok"])
        man = json.load(open(os.path.join(out, "opt_manifest.json")))
        self.assertEqual(
            (man["exit_code"], man["seed"], [s["seed"] for s in man["run"]["steps"]]), (0, None, [None, None])
        )

    def test_a_relative_output_and_spec_resolve_to_one_absolute_run_dir(self):
        rel = os.path.join("rel", "two")
        rc, so, se = self.cli(
            [
                "design", "--mode", "off", "spec.yaml", "--output", rel, "--seed", "1",
                "--num_designs", "1", "--steps", "design",
            ]
        )
        self.assertEqual(rc, 0, se)
        out = os.path.join(self.tmp, rel)
        for f in ("opt_configure.log", "steps.yaml", "design.done", "opt_manifest.json"):
            self.assertTrue(os.path.exists(os.path.join(out, f)), f)
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "rel", "rel")))
        self.assertTrue(
            open(os.path.join(out, "configure_argv.txt")).read().startswith(f"configure {self.spec} --output {out} ")
        )

    def test_absolute_output_and_spec_pass_through_unchanged(self):
        out = os.path.join(self.tmp, "abs_run")
        rc, so, se = self.cli(
            [
                "design", "--mode", "off", self.spec, "--output", out, "--seed", "1",
                "--num_designs", "1", "--steps", "design",
            ]
        )
        self.assertEqual(rc, 0, se)
        self.assertTrue(
            open(os.path.join(out, "configure_argv.txt")).read().startswith(f"configure {self.spec} --output {out} ")
        )
        self.assertEqual(json.load(open(os.path.join(out, "opt_manifest.json")))["exit_code"], 0)

    def test_a_spec_naming_msa_and_templates_is_configured_not_refused(self):
        spec = os.path.join(self.tmp, "spec_b.yaml")
        open(spec, "w").write(SPEC_MSA)
        out = os.path.join(self.tmp, "off_spec_b")
        rc, so, se = self.cli(
            ["design", "--mode", "off", spec, "--output", out, "--seed", "1", "--num_designs", "1", "--steps", "design"]
        )
        self.assertEqual(rc, 0, se)
        self.assertNotIn("refus", se.lower())
        self.assertNotIn("ERROR", se)
        self.assertNotIn(" msa", se.lower())
        self.assertTrue(os.path.exists(os.path.join(out, "steps.yaml")))
        self.assertTrue(os.path.exists(os.path.join(out, "design.done")))
        self.assertTrue(
            open(os.path.join(out, "configure_argv.txt")).read().startswith(f"configure {spec} --output {out} ")
        )

    def test_upstreams_options_reach_configure_as_given(self):
        out = os.path.join(self.tmp, "off_passthrough")
        rc, so, se = self.cli(
            [
                "design", "--mode", "off", "--num_designs", "3", self.spec, "--output", out, "--seed", "1",
                "--steps", "design", "--cache", os.path.join(self.tmp, "mine"),
                "--protocol", "peptide-anything", "--", "--budget", "5",
            ],
            BOLTZGEN_CACHE=os.path.join(self.tmp, "hf"),
        )
        self.assertEqual(rc, 0, se)
        conf = open(os.path.join(out, "configure_argv.txt")).read().splitlines()[0]
        self.assertEqual(
            conf,
            f"configure {self.spec} --output {out} --cache {os.path.join(self.tmp, 'mine')} --num_designs 3 --steps "
            "design --protocol peptide-anything --budget 5",
        )
        self.assertIn("num_designs: 3", open(os.path.join(out, "config", "design.yaml")).read())

    def stock_cmd(self, proof, with_step=True):
        cmd = design.stock_step_cmd(None, os.path.join(self.tmp, "never", "config", "design.yaml"), proof)
        return cmd if with_step else cmd[: cmd.index("--")]

    def test_stock_caller_refuses_with_a_kit_variable_or_kit_path(self):
        proof = os.path.join(self.tmp, "proof.json")
        base = self.stock_cmd(proof)
        clean, dropped = design.stock_env(_stubs.clean_env(self.site))
        self.assertTrue({"PYTHONPATH", "BOLTZGEN_OPT_TEST_GPU", "BOLTZGEN_OPT_HOME"} <= set(dropped), dropped)
        env = dict(clean, PYTHONPATH=self.site)
        r = subprocess.run(base, env=env, capture_output=True, text=True)
        self.assertEqual(r.returncode, codes.EXIT_NOT_ACTIVE, r.stderr)
        self.assertIn(
            "[boltzgen-opt stock] NOT STOCK: forbidden environment variables ['PYTHONPATH'], kit "
            "modules [], kit directories []",
            r.stderr,
        )
        self.assertIn(
            "[boltzgen-opt stock] ERROR: the original BoltzGen step requires a clean environment, isolated from the "
            f"kits (exit code {codes.EXIT_NOT_ACTIVE})",
            r.stderr,
        )
        self.assertNotIn("environment proven clean", r.stderr)
        rec = json.load(open(proof))
        self.assertEqual((rec["ok"], rec["forbidden_present"]), (False, ["PYTHONPATH"]))
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "never", "design.done")))
        r = subprocess.run(base, env=dict(clean, BOLTZGEN_OPT_WHATEVER="1"), capture_output=True, text=True)
        self.assertEqual(r.returncode, 3)
        self.assertIn("NOT STOCK: forbidden environment variables ['BOLTZGEN_OPT_WHATEVER']", r.stderr)
        kit_src = stack.kit_src(modes.KIT_STEP_RUNNER)
        code = "import sys; sys.path[:0] = %r; import boltzgen_opt.stock_design as s; sys.exit(s.main(%r))" % (
            [kit_src] + stack.package_roots(),
            base[base.index("--proof-json") :],
        )
        r = subprocess.run(
            [sys.executable, "-s", "-c", code], env=dict(clean, XA_FAST_INIT="1"), capture_output=True, text=True
        )
        self.assertEqual(r.returncode, 3, r.stderr)
        self.assertIn(
            "NOT STOCK: forbidden environment variables ['XA_FAST_INIT'], kit modules [], kit directories ['%s']"
            % kit_src,
            r.stderr,
        )
        rec = json.load(open(proof))
        self.assertEqual(
            (rec["ok"], rec["forbidden_present"], rec["kit_dirs_on_path"]), (False, ["XA_FAST_INIT"], [kit_src])
        )

    def test_stock_caller_with_a_clean_environment_writes_its_proof_before_anything_else(self):
        proof = os.path.join(self.tmp, "proof_clean.json")
        own = self.stock_cmd(proof, with_step=False)
        clean, _ = design.stock_env(_stubs.clean_env(self.site))
        r = subprocess.run(own, env=clean, capture_output=True, text=True)
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("usage: ... -- <seed|none> <config.yaml>", r.stderr)
        rec = json.load(open(proof))
        pins = stack.pins()["stock_environment"]
        self.assertEqual(
            (
                rec["ok"],
                rec["env_absent"],
                rec["kit_modules_loaded"],
                rec["kit_dirs_on_path"],
                rec["torch_loaded_before_proof"],
            ),
            (True, list(pins["must_be_absent_prefixes"]) + list(pins["must_be_absent_names"]), [], [], False),
        )
        i = own.index("--proof-json")

    def test_the_stock_caller_is_a_runnable_module(self):
        tree = ast.parse(open(stock_design.__file__, encoding="utf-8").read())
        mains = [
            n
            for n in tree.body
            if isinstance(n, ast.If)
            and isinstance(n.test, ast.Compare)
            and getattr(n.test.left, "id", None) == "__name__"
        ]
        self.assertEqual(len(mains), 1)
        self.assertIn("main", ast.dump(mains[0]))

    def test_the_stock_child_starts_this_trees_caller_before_site(self):
        proof = os.path.join(self.tmp, "proof_form.json")
        cmd = design.stock_step_cmd(5, "/x/config/design.yaml", proof)
        self.assertEqual(cmd[:4], [sys.executable, "-S", "-s", "-c"])
        self.assertEqual(cmd[4], design.stock_preamble())
        pre = cmd[4]
        self.assertTrue(
            pre.startswith(
                "import sys; sys.path[:0] = [p for p in %r if p not in sys.path]; import boltzgen_opt, "
                "opt_core.stock_proof; import site; site.main(); " % (stack.package_roots(),)
            ),
            pre,
        )
        self.assertIn("runpy.run_module('boltzgen_opt.stock_design', run_name='__main__', alter_sys=True)", pre)
        self.assertEqual(cmd[5:7], ["--proof-json", proof])
        self.assertEqual(cmd[cmd.index("--") :], ["--", "5", "/x/config/design.yaml"])
        self.assertNotIn("-m", cmd)

    def test_a_second_copy_of_the_package_within_reach_does_not_replace_this_trees_caller(self):
        """Check that another installed `boltzgen_opt` cannot replace this kit's `stock_design` module."""
        import site as _site

        other = os.path.join(self.tmp, "other_copy")
        os.makedirs(os.path.join(other, "boltzgen_opt"), exist_ok=True)
        open(os.path.join(other, "boltzgen_opt", "__init__.py"), "w").write("IMPOSTOR = True\n")
        open(os.path.join(other, "boltzgen_opt", "stock_design.py"), "w").write(
            "import sys\nprint('IMPOSTOR stock caller ran', file=sys.stderr)\nsys.exit(9)\n"
        )
        pth = os.path.join(os.path.dirname(self.pth), "aaa_bgopt_second_copy_test.pth")
        proof = os.path.join(self.tmp, "proof_other.json")
        own = self.stock_cmd(proof, with_step=False)
        clean, _ = design.stock_env(_stubs.clean_env(self.site))
        with open(pth, "w", encoding="utf-8") as fh:
            fh.write("import sys; sys.path.insert(0, %r); exec('import boltzgen_opt')\n" % other)
        try:
            r = subprocess.run(own, env=clean, capture_output=True, text=True)
            old = [sys.executable, "-s", "-m", "boltzgen_opt.stock_design"] + own[own.index("--proof-json") :]
            r0 = subprocess.run(old, env=clean, capture_output=True, text=True)
        finally:
            os.remove(pth)
        self.assertNotIn("IMPOSTOR", r.stderr + r.stdout)
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("[boltzgen-opt stock] usage: ... -- <seed|none> <config.yaml>", r.stderr)
        self.assertTrue(json.load(open(proof))["ok"])
        self.assertEqual((r0.returncode, "IMPOSTOR stock caller ran" in r0.stderr), (9, True), r0.stderr)

    def test_seed_default_rng_is_the_hooks_derivation_draw_for_draw(self):
        """Check that `stock_design` and `bg_hook` seed `default_rng(None)` identically."""
        probe = (
            "import json, numpy as np\n"
            "np.random.seed(2026)\n"
            "{install}\n"
            "draws = [int(np.random.default_rng().integers(0, 2**31)) for _ in range(3)]\n"
            "print(json.dumps([draws, int(np.random.get_state()[2]), "
            "int(np.random.default_rng(5).integers(0, 2**31))]))\n"
        )
        stock = subprocess.run(
            [
                sys.executable,
                "-c",
                probe.format(install="from boltzgen_opt import stock_design; stock_design.seed_default_rng(np)"),
            ],
            capture_output=True,
            text=True,
            env=_stubs.clean_env(self.site),
        )
        hook_env = dict(_stubs.clean_env(self.site))
        hook_env["PYTHONPATH"] = os.pathsep.join([stack.kit_src(modes.KIT_INFERENCE), hook_env.get("PYTHONPATH", "")])
        hook = subprocess.run(
            [sys.executable, "-c", probe.format(install="import bg_hook")], capture_output=True, text=True, env=hook_env
        )
        self.assertEqual(stock.returncode, 0, stock.stderr[-400:])
        self.assertEqual(hook.returncode, 0, hook.stderr[-400:])
        a, b = json.loads(stock.stdout.strip().splitlines()[-1]), json.loads(hook.stdout.strip().splitlines()[-1])
        self.assertEqual(a, b)
        self.assertEqual(len(set(a[0])), 3)
        plain = subprocess.run(
            [sys.executable, "-c", "import numpy as np; np.random.seed(2026); print(int(np.random.get_state()[2]))"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(a[1], int(plain.stdout))  # Constructing generators must not advance the seeded numpy stream.

    def test_seed_words_and_the_seed_line(self):
        self.assertEqual(stock_design.NO_SEED, "none")
        self.assertIsNone(stock_design.parse_seed("none"))
        self.assertEqual((stock_design.parse_seed("0"), stock_design.parse_seed("12")), (0, 12))
        self.assertTrue(stock_design.SEED_LINE.startswith("pl.seed_everything(seed, workers=True); random.seed(seed);"))
        compile(stock_design.SEED_LINE, "<seed>", "exec")
        self.assertEqual(stock_design.EXIT_NOT_STOCK, stock_proof.EXIT_NOT_STOCK)
        self.assertEqual(stock_design.PREFIX, "[boltzgen-opt stock]")


if __name__ == "__main__":
    unittest.main()
