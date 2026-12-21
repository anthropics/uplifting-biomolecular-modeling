"""Tests of exit codes for partly applied optimizations and unsupported options."""

import json
import os
import tempfile
import unittest

from .. import cli, manifest, modes, report, stack
from . import _fixtures as fx

PARTIAL_HEAD = "[rfdiffusion3-opt] WARNING: some optimizations were not applied ("


class TestReportLines(unittest.TestCase):
    def test_family_grammar_is_literal(self):
        self.assertEqual((report.EXIT_OK, report.EXIT_FAIL, report.EXIT_USAGE, report.EXIT_NOT_ACTIVE), (0, 1, 2, 3))
        self.assertEqual(report.ENV_ALLOW_PARTIAL, "RFDIFFUSION3_OPT_ALLOW_PARTIAL")
        # PACKAGE_ENV is stripped before running upstream in mode `off`.
        self.assertIn(report.ENV_ALLOW_PARTIAL, stack.PACKAGE_ENV)
        self.assertEqual((cli.EXIT_OK, cli.EXIT_FAIL, cli.EXIT_USAGE, cli.EXIT_NOT_ACTIVE), (0, 1, 2, 3))

    def test_partial_line(self):
        self.assertEqual(report.partial_line("read off"), PARTIAL_HEAD + "read off).")
        self.assertEqual(report.not_active_line("why"), "[rfdiffusion3-opt] NOT ACTIVE: why")

    def test_allow_partial_env(self):
        self.assertFalse(report.allow_partial_env({}))
        self.assertFalse(report.allow_partial_env({"RFDIFFUSION3_OPT_ALLOW_PARTIAL": "0"}))
        self.assertTrue(report.allow_partial_env({"RFDIFFUSION3_OPT_ALLOW_PARTIAL": "1"}))
        self.assertTrue(report.allow_partial_env({"RFDIFFUSION3_OPT_ALLOW_PARTIAL": " 1 "}))

    def test_verdict_precedence(self):
        partial = {"partial": True, "levers_fallback": ["RFD3_HOIST"], "partial_reason": "read off"}
        full = {"partial": False, "levers_fallback": [], "partial_reason": None}
        v = report.verdict(0, partial, False)
        self.assertEqual(
            (v["status"], v["exit_code"], v["partial"], v["partial_reason"], v["allow_partial"]),
            ("partial", 0, ["RFD3_HOIST"], "read off", False),
        )
        v = report.verdict(0, partial, True)
        self.assertEqual((v["status"], v["exit_code"], v["allow_partial"]), ("partial", 0, True))
        v = report.verdict(1, partial, True)  # A failed run keeps its own exit code.
        self.assertEqual((v["status"], v["exit_code"], v["partial"]), ("failed", 1, ["RFD3_HOIST"]))
        v = report.verdict(3, partial, True)  # A run that already exited 3 keeps that code even with --allow-partial.
        self.assertEqual((v["status"], v["exit_code"]), ("not_active", 3))
        v = report.verdict(0, full, False)
        self.assertEqual((v["status"], v["exit_code"], v["partial"]), ("ok", 0, []))
        v = report.verdict(0, None, False)
        self.assertEqual((v["status"], v["exit_code"]), ("ok", 0))

    def test_unserved_line_table(self):
        self.assertEqual(sorted(modes.UNSERVED), ["classifier-free guidance", "low_memory_mode", "symmetry sampler"])
        self.assertEqual(
            (modes.CFG_KEY, modes.LOWMEM_KEY, modes.SAMPLER_KIND_KEY),
            ("inference_sampler.use_classifier_free_guidance", "low_memory_mode", "inference_sampler.kind"),
        )
        line = [
            "out_dir=/o",
            "inputs=/s.json",
            "ckpt_path=/c",
            "diffusion_batch_size=8",
            "inference_sampler.step_scale=1.5",
            "seed=101",
            "dump_trajectories=True",
        ]
        self.assertFalse(modes.cfg_requested(line))
        self.assertFalse(modes.lowmem_requested(line))
        self.assertFalse(modes.symmetry_requested(line))
        for tok in (
            "inference_sampler.kind=symmetry",
            "++inference_sampler.kind=Symmetry",
            "inference_sampler.kind='symmetry'",
        ):
            self.assertTrue(modes.symmetry_requested(line + [tok]), tok)
            self.assertEqual(
                modes.line_unserved(line + [tok], "fast"),
                modes.unserved_reason("fast", "symmetry sampler", "inference_sampler.kind=symmetry"),
            )
            self.assertEqual(
                stack.line_refusal(line + [tok], "exact"),
                modes.unserved_reason("exact", "symmetry sampler", "inference_sampler.kind=symmetry"),
            )
            self.assertIsNone(stack.line_refusal(line + [tok], "off"))
        self.assertIsNone(modes.line_unserved(line + ["inference_sampler.kind=default"], "fast"))
        self.assertFalse(
            modes.cfg_requested(
                line + ["inference_sampler.use_classifier_free_guidance=true", "inference_sampler.cfg_scale=1.0"]
            )
        )
        self.assertTrue(
            modes.cfg_requested(
                line + ["inference_sampler.use_classifier_free_guidance=true", "inference_sampler.cfg_scale=2"]
            )
        )
        for tok in (
            "inference_sampler.use_classifier_free_guidance=True",
            "inference_sampler.use_classifier_free_guidance=true",
            "+inference_sampler.use_classifier_free_guidance=1",
            "++inference_sampler.use_classifier_free_guidance=yes",
        ):
            self.assertTrue(modes.cfg_requested(line + [tok]), tok)
            for mode in ("exact", "fast"):
                why = modes.line_unserved(line + [tok], mode)
                self.assertEqual(
                    why,
                    modes.unserved_reason(
                        mode, "classifier-free guidance", "inference_sampler.use_classifier_free_guidance=true"
                    ),
                    tok,
                )
                self.assertTrue(
                    why.startswith(
                        f"{mode} mode doesn't support this setting: classifier-free guidance "
                        "(inference_sampler.use_classifier_free_guidance=true), because it needs two "
                        "denoiser passes per step"
                    ),
                    why,
                )
                self.assertTrue(why.endswith("Use --mode off (or RFDIFFUSION3_OPT=off) for this run."), why)
                self.assertEqual(stack.line_refusal(line + [tok], mode), why)
            self.assertIsNone(modes.line_unserved(line + [tok], "off"))
            self.assertIsNone(stack.line_refusal(line + [tok], "off"))
        self.assertTrue(
            modes.cfg_requested(
                line + ["inference_sampler.use_classifier_free_guidance=true", "inference_sampler.cfg_scale=2.0"]
            )
        )
        # Upstream leaves CFG off when cfg_scale is 1.0, as in RFD3.py:65-67.
        self.assertFalse(
            modes.cfg_requested(
                line + ["inference_sampler.use_classifier_free_guidance=true", "inference_sampler.cfg_scale=1.0"]
            )
        )
        # Dict syntax is caught on the built model, not the command line.
        for tok in (
            "inference_sampler.use_classifier_free_guidance=False",
            "+inference_sampler.cfg_scale=2.0",
            "++inference_sampler.cfg_t_max=0.5",
            "~inference_sampler.cfg_features",
            "inference_sampler.cfg_features=[active_donor]",
            "out_dir=/runs/cfg_scale_sweep/use_classifier_free_guidance",
            "inputs=/specs/low_memory_mode.json",
            "inference_sampler.kind=default",
            "inference_sampler.allow_realignment=true",
            "inference_sampler.s_jitter_origin=0.5",
            "inference_sampler.fraction_of_steps_to_fix_motif=0.3",
            "inference_sampler={use_classifier_free_guidance: true}",
            "low_memory_mode=False",
        ):
            self.assertFalse(modes.cfg_requested(line + [tok]), tok)
            for mode in ("off", "exact", "fast"):
                self.assertIsNone(modes.line_unserved(line + [tok], mode), (tok, mode))
                self.assertIsNone(stack.line_refusal(line + [tok], mode), (tok, mode))
        for tok in ("low_memory_mode=True", "+low_memory_mode=true", "low_memory_mode=1"):
            self.assertTrue(modes.lowmem_requested(line + [tok]), tok)
            for mode in ("exact", "fast"):
                why = stack.line_refusal(line + [tok], mode)
                self.assertEqual(why, modes.unserved_reason(mode, "low_memory_mode", "low_memory_mode=true"))
                self.assertIn(
                    "doesn't support this setting: low_memory_mode (low_memory_mode=true), because the optimizations "
                    "need the full pair representation in memory",
                    why,
                )
            self.assertIsNone(stack.line_refusal(line + [tok], "off"))
        for mode in ("off", "exact", "fast"):
            self.assertIsNone(stack.line_refusal(line, mode), mode)
        for mode, text in (("exact", modes.COMPILE_UNDER_EXACT), ("fast", modes.COMPILE_UNDER_FAST)):
            reason = stack.line_refusal(line + ["compile_model=true"], mode)
            self.assertIsNotNone(reason, mode)
            self.assertEqual(reason, modes.route_refusal(line + ["compile_model=true"], mode))
            self.assertIn(text, reason)
        self.assertIsNone(stack.line_refusal(line + ["compile_model=true"], "off"))


class _Routes(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.bin = fx.fake_gpu(os.path.join(self.td.name, "bin"))
        self.patched = fx.fake_torch(fx.make_site(os.path.join(self.td.name, "p"), "patched"))
        self.pristine = fx.make_site(os.path.join(self.td.name, "s"), "pristine")
        fx.stub_cli(self.patched)
        fx.stub_cli(self.pristine)
        self.spec = fx.fake_spec(os.path.join(self.td.name, "public.json"))
        self.ckpt = os.path.join(self.td.name, "fake.ckpt")
        open(self.ckpt, "wb").write(b"not a checkpoint")

    def tearDown(self):
        self.td.cleanup()

    def _design(self, site, mode, extra=(), env=None, out="out"):
        out_dir = os.path.join(self.td.name, out)
        extra = list(extra)
        tail = extra[extra.index("--") + 1 :] if "--" in extra else []
        head = extra[: extra.index("--")] if "--" in extra else extra
        args = (
            ["design", "--mode", mode, "--ckpt", self.ckpt]
            + head
            + [f"inputs={self.spec}", f"out_dir={out_dir}", "diffusion_batch_size=2"]
            + tail
        )
        r = fx.run_cli(args, site, env=env, bin_dir=self.bin)
        return r, out_dir


class TestDesignExitRule(_Routes):
    def test_full_activation_with_evidence_exits_0(self):
        r, out = self._design(self.patched, "exact", env={"RFD3_FAKE_IMPORT_HOIST": "1"})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn(
            "[rfdiffusion3-opt] APPLIED rfd3.model.hoist RFD3_HOIST=True parts=dedup,downcast,pll,valid,where "
            "RFD3_COMPILE=False RFD3_TOKEN_SDPA=False",
            r.stderr,
        )
        self.assertNotIn(PARTIAL_HEAD, r.stderr)
        seen = json.load(open(os.path.join(out, "cli_seen.json")))
        self.assertIn("rfd3.model.hoist", seen["modules"])
        man = manifest.read(out)
        self.assertEqual(
            {k: man[k] for k in manifest.LEVER_KEYS},
            {
                "levers_applied": ["RFD3_CUDAGRAPH", "RFD3_FZT", "RFD3_HOIST", "RFD3_INIT_CHUNK"],
                "levers_fallback": [],
                "levers_unavailable": [],
                "partial": False,
                "partial_reason": None,
                "allow_partial": False,
            },
        )
        self.assertEqual(man["exit_code"], 0)
        self.assertEqual(man["activation_report"]["applied"], "read-at-import")
        self.assertEqual(man["activation_report"]["applied_describe"]["RFD3_HOIST"], True)
        self.assertIn("EXIT pid=", r.stderr)
        self.assertIn("source=memory RFD3_HOIST=True", r.stderr)
        self.assertIn("[rfdiffusion3-opt] APPLIED rfd3.model.layers.layer_utils RFD3_FZT=True installs=1", r.stderr)
        self.assertIn("fzt.installs=1", r.stderr)

    def test_warnings_channel_reopens_at_the_import(self):
        r, out = self._design(
            self.patched, "exact", env={"RFD3_FAKE_IMPORT_HOIST": "1", "RFD3_FAKE_BLANKET_IGNORE": "1"}
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("UserWarning: fake_op does not have a deterministic implementation", r.stderr)
        self.assertRegex(r.stderr, r"\[rfdiffusion3-opt\] WARNINGS pid=\d+ filters=\d+ blanket_ignore=0 \[")
        self.assertEqual(manifest.read(out)["activation_report"]["warnings_reopened"], 1)
        r, out = self._design(self.patched, "exact", env={"RFD3_FAKE_IMPORT_HOIST": "1"}, out="out2")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(manifest.read(out)["activation_report"]["warnings_reopened"], 0)
        self.assertIn("blanket_ignore=0", r.stderr)

    def test_reopen_warnings_keeps_every_other_filter(self):
        import warnings

        with warnings.catch_warnings():
            warnings.resetwarnings()
            warnings.filterwarnings("ignore", message=".*noise.*", category=DeprecationWarning)
            warnings.filterwarnings("ignore")
            self.assertEqual(report.reopen_warnings(), 1)
            self.assertEqual([f[0] for f in warnings.filters], ["ignore"])
            self.assertEqual(warnings.filters[0][1].pattern, ".*noise.*")
            self.assertEqual(report.reopen_warnings(), 0)
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("default")
                warnings.warn("x does not have a deterministic implementation", UserWarning)
            self.assertEqual(len(w), 1)
        self.assertIn("WARNINGS pid=", report.warnings_line())
        self.assertEqual(report.filter_str(("ignore", None, Warning, None, 0)), "ignore:Warning:*:*")

    def test_a_lost_optimization_warns_and_proceeds(self):
        for how, extra, env in (
            ("default", [], {}),
            ("flag", ["--allow-partial"], {}),
            ("env", [], {"RFDIFFUSION3_OPT_ALLOW_PARTIAL": "1"}),
        ):
            r, out = self._design(
                self.patched,
                "exact",
                extra=extra,
                env=dict(env, RFD3_FAKE_IMPORT_HOIST="1", RFD3_FAKE_DROP_SWITCH="1"),
                out=f"out_{how}",
            )
            self.assertEqual(r.returncode, 0, (how, r.stderr))
            self.assertEqual(r.stderr.count(PARTIAL_HEAD + "RFD3_HOIST was turned off after exact mode was enabled"), 1)
            self.assertTrue(os.path.exists(os.path.join(out, "cli_seen.json")), how)
            man = manifest.read(out)
            self.assertEqual(man["exit_code"], 0)
            self.assertTrue(man["partial"])
            self.assertEqual(man["allow_partial"], how != "default")
            self.assertEqual(man["levers_fallback"], ["RFD3_HOIST"])
            self.assertEqual(len([o for o in man["outputs"] if o["file"].endswith(".cif.gz")]), 2)

    def test_never_imported_is_partial(self):
        r, out = self._design(self.patched, "exact")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("[rfdiffusion3-opt] APPLIED none: rfd3.model.hoist is not imported", r.stderr)
        self.assertIn("[rfdiffusion3-opt] APPLIED none: rfd3.model.layers.layer_utils is not imported", r.stderr)
        self.assertIn("[rfdiffusion3-opt] APPLIED none: rfd3.model.cudagraph_sampler is not imported", r.stderr)
        self.assertIn(PARTIAL_HEAD + "rfd3.model.hoist was never imported; ", r.stderr)
        for reason in (
            "rfd3.model.layers.layer_utils was never imported",
            "rfd3.model.cudagraph_sampler was never imported",
        ):
            self.assertIn(reason, r.stderr)
        self.assertTrue(os.path.exists(os.path.join(out, "cli_seen.json")))
        man = manifest.read(out)
        self.assertEqual(
            (man["exit_code"], man["partial"], man["allow_partial"], sorted(man["levers_fallback"])),
            (0, True, False, sorted(["RFD3_HOIST", "RFD3_FZT", "RFD3_CUDAGRAPH", "RFD3_INIT_CHUNK"])),
        )
        self.assertEqual(man["activation_report"]["applied"], "none")
        r, out = self._design(self.patched, "exact", extra=["--allow-partial"], out="out2")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn(PARTIAL_HEAD + "rfd3.model.hoist was never imported", r.stderr)
        self.assertEqual((manifest.read(out)["exit_code"], manifest.read(out)["allow_partial"]), (0, True))

    def test_a_failed_run_keeps_its_own_code(self):
        r, out = self._design(self.patched, "exact", env={"RFD3_FAKE_EXIT": "1"})
        self.assertEqual(r.returncode, 1, r.stderr)
        man = manifest.read(out)
        self.assertEqual((man["exit_code"], man["partial"], man["allow_partial"]), (1, True, False))
        self.assertNotIn(PARTIAL_HEAD, r.stderr)

    def test_a_full_run_with_the_flag_records_no_allowance_effect(self):
        r, out = self._design(self.patched, "exact", extra=["--allow-partial"], env={"RFD3_FAKE_IMPORT_HOIST": "1"})
        self.assertEqual(r.returncode, 0, r.stderr)
        man = manifest.read(out)
        self.assertEqual((man["partial"], man["allow_partial"]), (False, True))
        self.assertNotIn(PARTIAL_HEAD, r.stderr)

    def test_off_route_records_the_flag_and_strips_the_switch(self):
        stockpy = fx.make_venv(self.td.name, self.pristine)
        r, out = self._design(
            self.pristine,
            "off",
            extra=["--allow-partial"],
            env={"RFDIFFUSION3_OPT_ALLOW_PARTIAL": "1", "RFDIFFUSION3_STOCK_PYTHON": stockpy},
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        man = manifest.read(out)
        self.assertEqual(
            {k: man[k] for k in manifest.LEVER_KEYS},
            {
                "levers_applied": [],
                "levers_fallback": [],
                "levers_unavailable": [],
                "partial": False,
                "partial_reason": None,
                "allow_partial": True,
            },
        )
        proof = man["stock_env_proof"]
        self.assertTrue(proof["ok"], proof)
        self.assertIsNone(proof["rfdiffusion3_opt_env"])
        self.assertTrue(
            all(
                n not in stack.strip_env({"RFDIFFUSION3_OPT_ALLOW_PARTIAL": "1", "RFDIFFUSION3_OPT": "exact", "X": "1"})
                for n in stack.PACKAGE_ENV
            )
        )
        self.assertNotIn(PARTIAL_HEAD, r.stderr)

    def test_guidance_and_symmetry_from_a_config_run(self):
        for i, sampler in enumerate(({"use_classifier_free_guidance": True, "cfg_scale": 1.5}, {"kind": "symmetry"})):
            env = {"RFD3_FAKE_IMPORT_HOIST": "1", "RFD3_FAKE_SAMPLER": json.dumps(sampler)}
            r, out = self._design(self.patched, "exact", env=env, out=f"config{i}")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertTrue(manifest.read(out)["outputs"])

    def test_an_unserved_line_runs_without_optimizations(self):
        for tok, feature, asked in (
            (
                "inference_sampler.use_classifier_free_guidance=True",
                "classifier-free guidance",
                "inference_sampler.use_classifier_free_guidance=true",
            ),
            (
                "+inference_sampler.use_classifier_free_guidance=true",
                "classifier-free guidance",
                "inference_sampler.use_classifier_free_guidance=true",
            ),
            ("inference_sampler.kind=symmetry", "symmetry sampler", "inference_sampler.kind=symmetry"),
        ):
            for extra in ([], ["--allow-partial"]):
                r, out = self._design(
                    self.patched,
                    "exact",
                    extra=extra + ["--", tok],
                    env={"RFD3_FAKE_IMPORT_HOIST": "1"},
                    out="unserved_" + tok.split("=")[0].split(".")[-1].lstrip("+") + str(len(extra)),
                )
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertIn(
                    f"WARNING: exact mode doesn't support this setting: {feature} ({asked}), because ", r.stderr
                )
                for absent in ("ACTIVE", "] APPLIED ", PARTIAL_HEAD, "Traceback"):
                    self.assertNotIn(absent, r.stderr)
                man = manifest.read(out)
                self.assertEqual((man["mode"], man["levers_applied"], bool(man["outputs"])), ("off", [], True))
        for tok in (
            "inference_sampler.cfg_scale=2.0",
            "inference_sampler.use_classifier_free_guidance=false",
            "low_memory_mode=False",
            "dump_trajectories=True",
        ):
            r, out = self._design(
                self.patched,
                "exact",
                extra=["--", tok],
                env={"RFD3_FAKE_IMPORT_HOIST": "1"},
                out="served_" + tok.split("=")[0].split(".")[-1],
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("] ACTIVE mode=exact ", r.stderr)
            self.assertNotIn("NOT ACTIVE", r.stderr)
            self.assertIn(tok, json.load(open(os.path.join(out, "cli_seen.json")))["argv"])
        for more in ([], ["inference_sampler.use_classifier_free_guidance=true"]):
            r, out = self._design(self.patched, "exact", extra=["--", "low_memory_mode=true", *more], out="low_memory")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("WARNING: exact mode doesn't support this setting: ", r.stderr)

    def test_cfg_override_passes_through_off(self):
        stockpy = fx.make_venv(self.td.name, self.pristine)
        r, out = self._design(
            self.pristine,
            "off",
            extra=["--", "inference_sampler.cfg_scale=2.0"],
            env={"RFDIFFUSION3_STOCK_PYTHON": stockpy},
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("inference_sampler.cfg_scale=2.0", json.load(open(os.path.join(out, "cli_seen.json")))["argv"])

    def test_check_records_the_flag(self):
        r = fx.run_cli(["check", "--mode", "exact", "--json", "--allow-partial"], self.patched, bin_dir=self.bin)
        self.assertEqual(r.returncode, 0, r.stderr)
        rep = json.loads(r.stdout)
        self.assertTrue(rep["allow_partial"])
        self.assertFalse(rep["partial"])
        r = fx.run_cli(["check", "--mode", "exact", "--json"], self.patched, bin_dir=self.bin)
        self.assertFalse(json.loads(r.stdout)["allow_partial"])
        r = fx.run_cli(["check", "--mode", "exact", "--allow-partial"], self.pristine, bin_dir=self.bin)
        self.assertEqual(r.returncode, 3)


class TestAutoloadExitRule(unittest.TestCase):
    """Tests for activation through the .pth autoload."""

    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.bin = fx.fake_gpu(os.path.join(self.td.name, "bin"))
        self.patched = fx.fake_torch(fx.make_site(os.path.join(self.td.name, "p"), "patched"))
        self.seen = os.path.join(self.td.name, "seen.json")

    def tearDown(self):
        self.td.cleanup()

    CODE = '''
import json, os, sys
import rfdiffusion3_opt._autoload as a
import rfd3
if os.environ.get("RFD3_FAKE_DROP_SWITCH") == "1":
    os.environ.pop("RFD3_HOIST", None)
import rfd3.model.hoist as h
from rfdiffusion3_opt import stack
print(json.dumps({"HOIST": h.HOIST, "partial": stack.applied_hook().partial, "status": {k: stack.status().get(k) for k in ("partial", "allow_partial", "levers_fallback", "applied")}}))
'''

    def test_a_lost_optimization_warns_and_proceeds(self):
        r = fx.run_py(
            self.CODE,
            self.patched,
            env={"RFDIFFUSION3_OPT": "exact", "RFD3_FAKE_SEEN": self.seen, "RFD3_FAKE_DROP_SWITCH": "1"},
            bin_dir=self.bin,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn(PARTIAL_HEAD + "RFD3_HOIST was turned off after exact mode was enabled", r.stderr)
        d = json.loads(r.stdout.strip().splitlines()[-1])
        self.assertFalse(d["HOIST"])
        self.assertEqual(d["partial"]["levers"], ["RFD3_HOIST"])
        self.assertEqual(
            d["status"],
            {"partial": True, "allow_partial": False, "levers_fallback": ["RFD3_HOIST"], "applied": "MISMATCH"},
        )

    def test_full_activation_proceeds(self):
        r = fx.run_py(
            self.CODE, self.patched, env={"RFDIFFUSION3_OPT": "exact", "RFD3_FAKE_SEEN": self.seen}, bin_dir=self.bin
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        d = json.loads(r.stdout.strip().splitlines()[-1])
        self.assertTrue(d["HOIST"])
        self.assertEqual(d["partial"], {})
        self.assertEqual(
            d["status"], {"partial": False, "allow_partial": False, "levers_fallback": [], "applied": "read-at-import"}
        )
        self.assertNotIn(PARTIAL_HEAD, r.stderr)

    def test_a_cfg_line_at_the_trigger_runs_without_optimizations(self):
        code = (
            "import os, sys, json, rfdiffusion3_opt._autoload as a\n"
            "import rfd3\n"
            "import rfd3.model.hoist as h\n"
            "import rfdiffusion3_opt\n"
            "st = rfdiffusion3_opt.status() or {}\n"
            "print(json.dumps({'seen': rfd3.SEEN, 'HOIST': h.HOIST, 'env': os.environ.get('RFD3_HOIST'), 'status': "
            "{k: st.get(k) for k in ('applied', 'partial', 'active')}}))"
        )
        argv = [
            "design",
            "out_dir=/o",
            "inputs=/s.json",
            "ckpt_path=/c",
            "inference_sampler.use_classifier_free_guidance=True",
        ]
        for inherited in ({}, {"RFD3_HOIST": "1"}):
            r = fx.run_py(
                code,
                self.patched,
                env=dict({"RFDIFFUSION3_OPT": "exact", "RFD3_FAKE_SEEN": self.seen}, **inherited),
                bin_dir=self.bin,
                argv=argv,
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("WARNING: exact mode doesn't support this setting: classifier-free guidance", r.stderr)
            d = json.loads(r.stdout)
            self.assertEqual((d["HOIST"], d["env"], d["status"]["active"]), (False, None, False))
        r = fx.run_py(
            code,
            self.patched,
            env={"RFDIFFUSION3_OPT": "exact", "RFD3_FAKE_SEEN": self.seen},
            bin_dir=self.bin,
            argv=argv[:-1],
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("] ACTIVE mode=exact ", r.stderr)
        r = fx.run_py(
            code,
            self.patched,
            env={"RFDIFFUSION3_OPT": "exact", "RFD3_FAKE_SEEN": self.seen},
            bin_dir=self.bin,
            argv=argv[:-1] + ["inference_sampler.cfg_scale=1.5", "inference_sampler.allow_realignment=true"],
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("] ACTIVE mode=exact ", r.stderr)


class TestWarmExitRule(_Routes):
    def _warm(self, extra=(), env=None):
        r = fx.run_cli(
            ["warm", "--mode", "exact", "--ckpt", self.ckpt, "--json"] + list(extra),
            self.patched,
            env=env,
            bin_dir=self.bin,
        )
        res = json.loads(r.stdout) if r.stdout.strip() else None
        return r, res, (res or {}).get("log")

    def test_full_activation(self):
        fx.stub_engine(self.patched)
        r, res, log = self._warm()
        self.assertEqual(r.returncode, 0, r.stderr + (open(log).read() if log else ""))
        self.assertIn("WARM PASS mode=exact", r.stderr)
        self.assertIn("RFD3_HOIST=True", res["applied"])
        self.assertEqual((res["partial"], res["partial_reason"], res["allow_partial"]), ([], None, False))
        self.assertNotIn(PARTIAL_HEAD, r.stderr)

    def test_a_lost_optimization_warns_and_passes(self):
        fx.stub_engine(self.patched)
        for how, extra, env in (
            ("default", [], {}),
            ("flag", ["--allow-partial"], {}),
            ("env", [], {"RFDIFFUSION3_OPT_ALLOW_PARTIAL": "1"}),
        ):
            r, res, log = self._warm(extra=extra, env=dict(env, RFD3_FAKE_DROP_SWITCH="1"))
            self.assertEqual(r.returncode, 0, (how, r.stderr))
            self.assertIn("WARM PASS mode=exact", r.stderr)
            self.assertIn(PARTIAL_HEAD + "RFD3_HOIST was turned off after exact mode was enabled", r.stderr)
            self.assertEqual(
                (res["status"], res["partial"], res["allow_partial"]), ("PASS", ["RFD3_HOIST"], how != "default")
            )


if __name__ == "__main__":
    unittest.main()
