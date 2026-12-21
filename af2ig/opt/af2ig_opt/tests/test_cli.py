"""End-to-end CLI tests, run in subprocesses against a stub driver."""

import json
import re
import os
import tempfile
import sys
import unittest
from unittest import mock

from opt_core import gates as core_gates

from af2ig_opt import cli, modes, registry, report
from . import _stubs


class TestCli(unittest.TestCase):
    PEAK_RE = re.compile(r"^\[af2ig-opt\] PEAK item=(\S+) inuse_gib=([0-9.]+)$")
    NOTE_RE = re.compile(
        r"^\[af2ig-opt\] PEAK-NOTE scope=pass items=(\d+) inuse_gib=([0-9.]+) source=peak_bytes_in_use reset=none( unread=(\d+) reason=\S+| reason=\S+)?$"
    )

    def assert_peak_lines(self, err, names, gib="4.66"):
        """Check for one PEAK line per design and a single PEAK-NOTE line.

        The stub driver reports a peak of 5000000000 bytes, or 4.66 GiB.
        """
        peaks = [m.groups() for m in map(self.PEAK_RE.match, err.splitlines()) if m]
        notes = [m.groups() for m in map(self.NOTE_RE.match, err.splitlines()) if m]
        self.assertEqual(sorted(p[0] for p in peaks), sorted(names), err)
        self.assertEqual({p[1] for p in peaks}, {gib}, err)
        self.assertEqual(len(notes), 1, err)
        self.assertEqual(notes[0][:3], (str(len(names)), gib, None), err)
        self.assertNotIn(" PEAK ", "\n".join(l for l in err.splitlines() if not self.PEAK_RE.match(l)))

    def test_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            tree, env = _stubs.make_tree(tmp)
            rc, out, err = _stubs.run_cli(["check", "--mode", "exact"], env)
            self.assertEqual(rc, 0, err)
            self.assertIn(
                "DRY-RUN mode=exact line=-fast -precompile 6 -program_cache <programs> -prefetch 2 -overlap_output 1 "
                "levers=L6,L1,U1,L7,L13,L15,L16,ccache precompile=6 jit=on:",
                err,
            )
            self.assertIn(" core=ok pins=ok checkout=ok weights=ok jax=", err)
            rc, out, err = _stubs.run_cli(["check", "--mode", "fast", "--json"], env)
            self.assertEqual(rc, 0, err)
            self.assertIn(
                "line=-fast -precompile 6 -subbatch 128 -flash_attn -fused_triattn -fused_trimul -opm_reassoc "
                "-tmpl_pointwise_sub 8192 -program_cache <programs> -prefetch 2 -overlap_output 1 "
                "levers=L6,L1,U1,L7,L9,L8,L10,L11,L12,L18,L19,L13,L15,L16,ccache",
                err,
            )
            rep = json.loads(out)
            self.assertFalse(rep["active"])
            self.assertTrue(rep["dry_run"])
            self.assertEqual(rep["mode"], "fast")
            rc, out, err = _stubs.run_cli(["check", "--mode", "off"], env)
            self.assertEqual(rc, 0, err)
            self.assertIn("DRY-RUN mode=off line=none levers=none", err)
            # With neither --mode nor AF2IG_OPT, the mode defaults to `fast`.
            rc, out, err = _stubs.run_cli(["check"], env)
            self.assertIn("mode=fast", err)
            self.assertEqual((modes.DEFAULT_MODE, modes.FOLDED), ("fast", {}))
            # AF2IG_OPT sets the mode, and a conflicting --mode is rejected.
            rc, out, err = _stubs.run_cli(["check"], dict(env, AF2IG_OPT="exact"))
            self.assertIn("mode=exact", err)
            rc, out, err = _stubs.run_cli(["check", "--mode", "fast"], dict(env, AF2IG_OPT="exact"))
            self.assertEqual(rc, cli.EXIT_USAGE)
            rc, out, err = _stubs.run_cli(["check"], dict(env, AF2IG_OPT="bogus"))
            self.assertEqual(rc, cli.EXIT_USAGE)
            self.assertIn("unknown mode 'bogus'", err)
            rc, out, err = _stubs.run_cli(
                ["pred", "--pdbdir", tree, "--out", os.path.join(tmp, "x")], dict(env, AF2IG_OPT="bogus")
            )
            self.assertEqual(rc, cli.EXIT_USAGE)
            self.assertIn("unknown mode 'bogus'", err)
            self.assertFalse(os.path.exists(os.path.join(tmp, "x", "pdbs")))
            # A misspelled AF2IG_OPT* variable is rejected, not ignored.
            for verb in (["check"], ["pred", "--mode", "exact", "--pdbdir", tree, "--out", os.path.join(tmp, "y")]):
                rc, out, err = _stubs.run_cli(verb, dict(env, AF2IG_OPT_MODE="exact"))
                self.assertEqual(rc, cli.EXIT_USAGE)
                self.assertIn("unknown environment variable(s): AF2IG_OPT_MODE.", err)
            self.assertFalse(os.path.exists(os.path.join(tmp, "y")))

    def test_pins_drift_runs_named(self):
        """Test that a package version other than the pinned one is reported but still runs."""
        with tempfile.TemporaryDirectory() as tmp:
            tree, env = _stubs.make_tree(tmp, pins_ok=False)
            rc, out, err = _stubs.run_cli(["check", "--mode", "exact"], env)
            self.assertEqual(rc, 0, err)
            self.assertIn("pins=drift", err)
            self.assertNotIn("would_refuse", err)
            self.assertRegex(err, r"note='some packages differ from the tested versions: \S+=\S+ \(want 0\.0\.1\)")
            in_dir, names = _stubs.inputs(tmp, 1)
            rc, out, err = _stubs.run_cli(
                ["pred", "--mode", "exact", "--pdbdir", in_dir, "--out", os.path.join(tmp, "o")], env
            )
            self.assertEqual(rc, 0, err)
            self.assertIn("] ACTIVE mode=exact", err)
            self.assertIn("note='some packages differ from the tested versions: ", err)
            self.assertNotIn("NOT ACTIVE", err)
            rc, out, err = _stubs.run_cli(
                ["pred", "--mode", "off", "--pdbdir", in_dir, "--out", os.path.join(tmp, "o2")], env
            )
            self.assertEqual(rc, 0, err)
            self.assertNotIn("NOT ACTIVE", err)

    def test_absent_pin_refuses_and_force_runs(self):
        """Test that a missing pinned package blocks runs unless AF2IG_OPT_FORCE=1."""
        with tempfile.TemporaryDirectory() as tmp:
            tree, env = _stubs.make_tree(tmp, pins_absent=True)
            rc, out, err = _stubs.run_cli(["check", "--mode", "exact"], env)
            self.assertEqual(rc, cli.EXIT_INACTIVE)
            self.assertIn("would_refuse", err)
            self.assertIn("pins=unmet", err)
            self.assertIn("af2ig-no-such-distribution: not installed; want 1.0", err)
            rc, out, err = _stubs.run_cli(["check", "--mode", "exact"], dict(env, AF2IG_OPT_FORCE="1"))
            self.assertEqual(rc, 0)
            self.assertIn("pins=forced", err)
            in_dir, names = _stubs.inputs(tmp, 1)
            rc, out, err = _stubs.run_cli(
                ["pred", "--mode", "exact", "--pdbdir", in_dir, "--out", os.path.join(tmp, "o")], env
            )
            self.assertEqual(rc, cli.EXIT_INACTIVE)
            self.assertIn("NOT ACTIVE", err)
            rc, out, err = _stubs.run_cli(
                ["pred", "--mode", "off", "--pdbdir", in_dir, "--out", os.path.join(tmp, "o2")], env
            )
            self.assertEqual(rc, cli.EXIT_INACTIVE)
            self.assertIn("NOT ACTIVE", err)

    def test_pred_both_arms(self):
        with tempfile.TemporaryDirectory() as tmp:
            tree, env = _stubs.make_tree(tmp)
            in_dir, names = _stubs.inputs(tmp, 2)
            out = os.path.join(tmp, "off")
            rc, so, err = _stubs.run_cli(["pred", "--mode", "off", "--pdbdir", in_dir, "--out", out, "--det", "1"], env)
            self.assertEqual(rc, 0, err)
            self.assertIn("[det] applied level=1 XLA_FLAGS='--xla_gpu_autotune_level=0'", err)
            self.assertIn("[af2ig-opt] STOCK line=", err)
            self.assertNotIn("ACTIVE mode", err)
            self.assertRegex(
                err,
                r"(?m)^\[af2ig-opt\] STOCK line='-pdbdir \S+ -outpdbdir \S+ -scorefilename \S+ -checkpoint_name \S+ -af2_dir \S+ -timers \S+' det=level=1 stripped=\S+$",
            )
            self.assertRegex(
                err,
                r"(?m)^\[af2ig-opt stock\] ENV-CLEAN ok: absent=AF2IG_OPT,\S+ kit_modules=none kit_dirs=none no_user_site=True autoload=none package_modules=af2ig_opt det=1$",
            )
            self.assertLess(err.index("[af2ig-opt] STOCK line="), err.index("[af2ig-opt stock] ENV-CLEAN ok: "))
            self.assertIn(
                "[af2ig-opt] LEVER name=L6 state=off reason=the_stock_arm_applies_no_lever impl=predict_pdb "
                "origin=kit strategy=F6.host_sync_elimination flag=-host_outputs arm=off",
                err,
            )
            self.assertNotIn("state=on", err)
            self.assertIn("EXIT pid=", err)
            self.assertIn("mode=off route=cli items=2/2 det=on driver_rc=0", err)
            self.assert_peak_lines(err, names)
            self.assertEqual(_stubs.run_files(out), ["check.point", "out.sc", "pdbs"])
            lines = _stubs.records(so)
            self.assertEqual(lines[0]["kind"], "proc_start")
            self.assertNotIn("-fast", lines[0]["argv"])
            self.assertEqual(lines[0]["env"]["XLA_FLAGS"], "--xla_gpu_autotune_level=0")
            self.assertEqual([l["kind"] for l in lines].count("design"), 2)
            self.assertIn('"kind": "design"', so)
            for n in names:
                self.assertTrue(os.path.isfile(os.path.join(out, "pdbs", n + "_af2pred.pdb")))
            out = os.path.join(tmp, "exact")
            rc, so, err = _stubs.run_cli(["pred", "--mode", "exact", "--pdbdir", in_dir, "--out", out], env)
            self.assertEqual(rc, 0, err)
            self.assertIn(
                "[af2ig-opt] ACTIVE mode=exact route=cli line=-fast -precompile 6 -program_cache <programs> "
                "-prefetch 2 -overlap_output 1 levers=L6,L1,U1,L7,L13,L15,L16,ccache precompile=6 jit=on:",
                err,
            )
            self.assertIn("mode=exact route=cli items=2/2 det=off driver_rc=0", err)
            self.assert_peak_lines(err, names)
            self.assertIn("partial=none", err)
            self.assertEqual([l for l in err.splitlines() if " state=on " in l and "arm=exact" in l].__len__(), 8)
            first = _stubs.records(so)[0]
            self.assertEqual(
                first["argv"][-9:],
                ["-fast", "-precompile", "6", "-program_cache", "<programs>", "-prefetch", "2", "-overlap_output", "1"],
            )
            self.assertEqual(first["env"]["XLA_FLAGS"], modes.XLA_GRAPHS)
            self.assertEqual(_stubs.run_files(out), ["check.point", "out.sc", "pdbs"])
            out = os.path.join(tmp, "fast")
            rc, so, err = _stubs.run_cli(
                ["pred", "--mode", "fast", "--pdbdir", in_dir, "--out", out, "--det", "1"], env
            )
            self.assertEqual(rc, 0, err)
            self.assertIn(
                "ACTIVE mode=fast route=cli line=-fast -precompile 6 -subbatch 128 -flash_attn -fused_triattn "
                "-fused_trimul -opm_reassoc -tmpl_pointwise_sub 8192 -program_cache <programs> -prefetch 2 "
                "-overlap_output 1 levers=L6,L1,U1,L7,L9,L8,L10,L11,L12,L18,L19,L13,L15,L16,ccache",
                err,
            )
            self.assert_peak_lines(err, names)
            first = _stubs.records(so)[0]
            self.assertEqual(
                first["argv"][-17:],
                [
                    "-fast", "-precompile", "6", "-subbatch", "128", "-flash_attn", "-fused_triattn", "-fused_trimul",
                    "-opm_reassoc", "-tmpl_pointwise_sub", "8192", "-program_cache", "<programs>", "-prefetch", "2",
                    "-overlap_output", "1",
                ],
            )
            self.assertEqual(first["env"]["XLA_FLAGS"], modes.XLA_GRAPHS + " --xla_gpu_autotune_level=0")

    def test_pred_lost_optimization_warns_and_exits_0(self):
        self.assertEqual(
            cli.stack.lost(
                {"partial": ["L11"]}, [{"kind": "fused_trimul", "final": True, "fallback": 1, "errors": {"Refusal": 1}}]
            ),
            [],
        )
        with tempfile.TemporaryDirectory() as tmp:
            tree, env = _stubs.make_tree(tmp)
            in_dir, names = _stubs.inputs(tmp, 2)
            env = dict(env, STUB_FTRIMUL_SERVED="0")
            out = os.path.join(tmp, "fast")
            rc, so, err = _stubs.run_cli(["pred", "--mode", "fast", "--pdbdir", in_dir, "--out", out], env)
            self.assertEqual(rc, 0, err)
            self.assertIn("WARNING: optimization L11 ", err)
            self.assertIn("partial=L11 allow_partial=off", err)
            self.assertNotIn("PARTIAL allowed", err)
            self.assertIn("items=2/2", err)
            self.assertTrue(all(os.path.isfile(os.path.join(out, "pdbs", n + "_af2pred.pdb")) for n in names))
            out2 = os.path.join(tmp, "fast_allowed")
            rc, so, err = _stubs.run_cli(
                ["pred", "--mode", "fast", "--pdbdir", in_dir, "--out", out2, "--allow-partial"], env
            )
            self.assertEqual(rc, 0, err)
            self.assertIn("WARNING: optimization L11 ", err)
            self.assertIn("partial=L11 allow_partial=on", err)
            self.assertNotIn("NOT ACTIVE", err)
            out3 = os.path.join(tmp, "fast_env")
            rc, so, err = _stubs.run_cli(
                ["pred", "--pdbdir", in_dir, "--out", out3], dict(env, AF2IG_OPT="fast", AF2IG_OPT_ALLOW_PARTIAL="1")
            )
            self.assertEqual(rc, cli.EXIT_USAGE, err)
            self.assertIn("unknown environment variable(s): AF2IG_OPT_ALLOW_PARTIAL.", err)
            self.assertFalse(os.path.exists(out3))

    def test_pred_incomplete_exits_1_never_partial(self):
        with tempfile.TemporaryDirectory() as tmp:
            tree, env = _stubs.make_tree(tmp)
            in_dir, names = _stubs.inputs(tmp, 2)
            out = os.path.join(tmp, "o")
            rc, so, err = _stubs.run_cli(
                ["pred", "--mode", "exact", "--pdbdir", in_dir, "--out", out, "--allow-partial"],
                dict(env, STUB_DRIVER_SKIP_TAG=names[0]),
            )
            self.assertEqual(rc, cli.EXIT_FAIL, err)
            self.assertIn("items=1/2", err)
            self.assertIn("partial=none", err)
            self.assertNotIn("NOT ACTIVE", err)
            # An incomplete run still exits 1 if an optimization went unused.
            rc, so, err = _stubs.run_cli(
                ["pred", "--mode", "fast", "--pdbdir", in_dir, "--out", os.path.join(tmp, "o2")],
                dict(env, STUB_DRIVER_SKIP_TAG=names[0], STUB_FLASH_SERVED="0"),
            )
            self.assertEqual(rc, cli.EXIT_FAIL, err)
            self.assertIn("items=1/2", err)
            self.assertIn("partial=L8 allow_partial=off", err)
            self.assertIn("LEVER name=L8 state=skipped reason=no_Attention_calls_used_the_optimized_code", err)
            self.assertNotIn("NOT ACTIVE", err)
            self.assertNotIn("exit 3", err)
            self.assertNotIn("PARTIAL allowed", err)
            # A design that fails in the model is retried once, and the run exits 1 if it fails again.
            rc, so, err = _stubs.run_cli(
                ["pred", "--mode", "fast", "--pdbdir", in_dir, "--out", os.path.join(tmp, "o3")],
                dict(env, STUB_DRIVER_SKIP_TAG=names[0], STUB_DRIVER_ERROR="RuntimeError('stub')"),
            )
            self.assertEqual((rc, err.count("Trying them again")), (cli.EXIT_FAIL, 1), err)
            self.assertIn("items=1/2", err)

    def test_pred_without_driver_records_names_the_absence(self):
        with tempfile.TemporaryDirectory() as tmp:
            tree, env = _stubs.make_tree(tmp)
            in_dir, names = _stubs.inputs(tmp, 1)
            out = os.path.join(tmp, "o")
            rc, so, err = _stubs.run_cli(
                ["pred", "--mode", "exact", "--pdbdir", in_dir, "--out", out], dict(env, STUB_DRIVER_NO_TIMERS="1")
            )
            self.assertEqual(rc, cli.EXIT_INACTIVE, err)
            self.assertIn("partial=L6,L1,U1,L7,L13,L15,L16,ccache allow_partial=off", err)
            self.assertIn("items=1/1", err)
            self.assertNotIn(" state=on ", "\n".join(l for l in err.splitlines() if " arm=" in l))
            self.assertIn(
                "LEVER name=L6 state=skipped "
                "reason=could_not_confirm_that_it_ran,_because_timers.jsonl_has_no_records impl=predict_pdb "
                "origin=kit strategy=F6.host_sync_elimination flag=-host_outputs arm=exact",
                err,
            )
            self.assertIn(
                "NOT ACTIVE: partial activation — levers=L6,L1,U1,L7,L13,L15,L16,ccache (L6: could not confirm that "
                "it ran, because timers.jsonl has no records; L1: ",
                err,
            )
            self.assertIn("); exit 3 (--allow-partial records and proceeds)", err)
            rc, so, err = _stubs.run_cli(
                ["pred", "--mode", "exact", "--allow-partial", "--pdbdir", in_dir, "--out", os.path.join(tmp, "o2")],
                dict(env, STUB_DRIVER_NO_TIMERS="1"),
            )
            self.assertEqual(rc, 0, err)
            self.assertIn(
                "PARTIAL allowed: levers=L6,L1,U1,L7,L13,L15,L16,ccache (L6: could not confirm that it ran, because "
                "timers.jsonl has no records; L1: ",
                err,
            )

    def test_usage_refusals(self):
        with tempfile.TemporaryDirectory() as tmp:
            tree, env = _stubs.make_tree(tmp)
            in_dir, names = _stubs.inputs(tmp, 1)
            rc, out, err = _stubs.run_cli(
                [
                    "pred", "--mode", "exact", "--pdbdir", in_dir, "--out", os.path.join(tmp, "o"),
                    "--", "-subbatch", "256",
                ],
                env,
            )
            self.assertEqual(rc, cli.EXIT_USAGE)
            self.assertIn("cannot follow --", err)
            rc, out, err = _stubs.run_cli(
                ["pred", "--mode", "exact", "--pdbdir", os.path.join(tmp, "nowhere"), "--out", os.path.join(tmp, "o")],
                env,
            )
            self.assertEqual(rc, cli.EXIT_USAGE)

    def test_precompile_usage_refusals(self):
        with tempfile.TemporaryDirectory() as tmp:
            tree, env = _stubs.make_tree(tmp)
            in_dir, _ = _stubs.inputs(tmp, 1)
            rc, _, err = _stubs.run_cli(
                ["pred", "--mode", "off", "--precompile", "--pdbdir", in_dir, "--out", os.path.join(tmp, "off_pre")],
                env,
            )
            self.assertEqual(rc, cli.EXIT_USAGE)
            self.assertIn("--precompile cannot be used with --mode off", err)
            self.assertIn("use --mode exact", err)
            self.assertFalse(os.path.exists(os.path.join(tmp, "off_pre", "pdbs")))
            for bad in ("0", "-1", "-3"):
                rc, _, err = _stubs.run_cli(
                    [
                        "pred", "--mode", "exact", "--precompile", bad, "--pdbdir", in_dir,
                        "--out", os.path.join(tmp, "bad" + bad),
                    ],
                    env,
                )
                self.assertEqual(rc, cli.EXIT_USAGE)
                self.assertIn(f"--precompile must be at least 1, got {bad}", err)
                self.assertFalse(os.path.exists(os.path.join(tmp, "bad" + bad, "pdbs")))

    def test_warm_runs_the_stock_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            tree, env = _stubs.make_tree(tmp)
            rc, out, err = _stubs.run_cli(["warm", "--out", os.path.join(tmp, "w")], env)
            self.assertEqual(rc, 0, err)
            self.assertIn("WARM PASS", err)
            self.assertIn("STOCK line=", err)
            self.assertNotIn("ACTIVE mode", err)
            self.assertTrue(os.path.isfile(os.path.join(tmp, "w", "out", "pdbs", "1brs_bb_1to1_af2pred.pdb")))
            rc, out, err = _stubs.run_cli(["warm"], env)
            self.assertEqual(rc, 0, err)
            self.assertIn("out=discarded", err)


class TestFlashAttnLever(unittest.TestCase):
    def test_resolve_and_refusals(self):
        kit = _stubs.KIT
        r = modes.resolve("fast", kit)
        self.assertEqual(r.flags[-12:-8], ["-flash_attn", "-fused_triattn", "-fused_trimul", "-opm_reassoc"])
        self.assertEqual(r.levers[-10:], ["L8", "L10", "L11", "L12", "L18", "L19", "L13", "L15", "L16", "ccache"])
        self.assertNotIn("-flash_attn", modes.resolve("exact", kit).flags)
        self.assertIn("-flash_attn", modes.resolve("big", kit).flags)

    def test_switch_defaults_are_pinned(self):
        from af2ig_opt import flash_attn

        with mock.patch.object(flash_attn, "_serve") as sv:
            sv.return_value = mock.Mock(
                ledger=mock.Mock(return_value=object()),
                kernel_origin=mock.Mock(return_value="core"),
                FALLBACK_REASONS=("no_pair_bias",),
            )
            conf = flash_attn.configure()
        self.assertEqual((conf["min_tokens"], conf["gate_source"], conf["all_calls"]), (0, "provider", False))
        self.assertFalse(hasattr(flash_attn, "MIN_TOKENS"))

    def test_levers_off_and_ccache(self):
        """Test that MODEL_OPT_LEVERS_OFF removes the named optimizations, including the compile cache."""
        with tempfile.TemporaryDirectory() as tmp:
            tree, env = _stubs.make_tree(tmp)
            in_dir, names = _stubs.inputs(tmp, 2)
            rc, so, err = _stubs.run_cli(
                ["pred", "--mode", "exact", "--pdbdir", in_dir, "--out", os.path.join(tmp, "e")], env
            )
            self.assertEqual(rc, 0, err)
            jit_dir = os.path.join(tmp, "cache", "jit")
            m = re.search(r" levers=L6,L1,U1,L7,L13,L15,L16,ccache precompile=6 jit=on:(\S+) jax=", err)
            self.assertTrue(m, err)
            self.assertTrue(m.group(1).startswith(jit_dir + os.sep) and m.group(1).endswith(os.sep + "jax"), m.group(1))
            self.assertTrue(os.path.isdir(m.group(1)))
            self.assertRegex(
                err,
                r"LEVER name=ccache state=on impl=capture\.xla_cache origin=core strategy=F3\.jit_cache_keyed flag=JAX_COMPILATION_CACHE_DIR arm=exact evidence=child_env:_JAX_COMPILATION_CACHE_DIR=\S+/jax_source=default_key=jax\S+_entries=0->0_stored=0\n",
            )
            self.assertIn("partial=none", err)
            self.assertNotIn("levers_off=", err)
            abl = dict(env, MODEL_OPT_LEVERS_OFF="L8,ccache,FOO")
            rc, so, err = _stubs.run_cli(
                ["pred", "--mode", "fast", "--pdbdir", in_dir, "--out", os.path.join(tmp, "f")], abl
            )
            self.assertEqual(rc, 0, err)
            self.assertIn(
                "ACTIVE mode=fast route=cli line=-fast -precompile 6 -subbatch 128 -fused_triattn "
                "-fused_trimul -opm_reassoc -tmpl_pointwise_sub 8192 -program_cache <programs> -prefetch 2 "
                "-overlap_output 1 levers=L6,L1,U1,L7,L9,L10,L11,L12,L18,L19,L13,L15,L16 "
                "levers_off=L8,ccache precompile=6 jit=off:levers_off jax=",
                err,
            )
            self.assertIn("note='MODEL_OPT_LEVERS_OFF: unknown id(s) FOO ignored'", err)
            self.assertIn(
                "LEVER name=L8 state=off reason=levers_off:MODEL_OPT_LEVERS_OFF impl=opt_core.pallas.serve.attention "
                "origin=core strategy=F1.flash_triatt flag=-flash_attn arm=fast",
                err,
            )
            self.assertIn(
                "LEVER name=ccache state=off reason=levers_off:MODEL_OPT_LEVERS_OFF impl=capture.xla_cache "
                "origin=core strategy=F3.jit_cache_keyed flag=JAX_COMPILATION_CACHE_DIR arm=fast",
                err,
            )
            self.assertIn("partial=none", err)
            self.assertNotIn("NOT ACTIVE", err)
            first = _stubs.records(so)[0]
            self.assertEqual(
                first["argv"][-16:],
                [
                    "-fast", "-precompile", "6", "-subbatch", "128", "-fused_triattn", "-fused_trimul", "-opm_reassoc",
                    "-tmpl_pointwise_sub", "8192", "-program_cache", "<programs>", "-prefetch", "2",
                    "-overlap_output", "1",
                ],
            )
            self.assertNotIn("-flash_attn", first["argv"])
            self.assertEqual(
                sorted(
                    l.split(" name=")[1].split()[0] for l in err.splitlines() if " state=on " in l and "arm=fast" in l
                ),
                sorted(["L6", "L1", "U1", "L7", "L9", "L10", "L11", "L12", "L18", "L19", "L13", "L15", "L16"]),
            )
            rc, so, err = _stubs.run_cli(
                ["pred", "--mode", "exact", "--pdbdir", in_dir, "--out", os.path.join(tmp, "x")],
                dict(env, MODEL_OPT_LEVERS_OFF="L1"),
            )
            self.assertEqual(rc, 0, err)
            self.assertIn(
                " line=-host_outputs -sort_by_length -precompile 6 -program_cache <programs> -prefetch 2 "
                "-overlap_output 1 levers=L6,U1,L7,L13,L15,L16,ccache levers_off=L1 precompile=6 jit=on:",
                err,
            )
            self.assertEqual(
                _stubs.records(so)[0]["argv"][-10:],
                [
                    "-host_outputs", "-sort_by_length", "-precompile", "6", "-program_cache", "<programs>",
                    "-prefetch", "2", "-overlap_output", "1",
                ],
            )
            self.assertIn("LEVER name=L6 state=on ", err)
            self.assertIn("LEVER name=L1 state=off reason=levers_off:MODEL_OPT_LEVERS_OFF ", err)
            rc, _, err = _stubs.run_cli(["check", "--mode", "exact"], dict(env, MODEL_OPT_LEVERS_OFF="U1 L9"))
            self.assertEqual(rc, 0, err)
            self.assertIn(
                "DRY-RUN mode=exact line=-host_outputs -device_params -precompile 6 -program_cache <programs> "
                "-prefetch 2 -overlap_output 1 levers=L6,L1,L7,L13,L15,L16,ccache levers_off=U1 precompile=6 jit=on:",
                err,
            )
            self.assertIn("note='MODEL_OPT_LEVERS_OFF: L9 not used by mode exact (ignored)'", err)
            preset = os.path.join(tmp, "preset")
            kept = dict(env, JAX_COMPILATION_CACHE_DIR=preset, MODEL_OPT_LEVERS_OFF="L8")
            rc, _, err = _stubs.run_cli(["check", "--mode", "fast"], kept)
            self.assertEqual(rc, 0, err)
            self.assertIn(
                " levers=L6,L1,U1,L7,L9,L10,L11,L12,L18,L19,L13,L15,L16,ccache levers_off=L8 "
                f"precompile=6 jit=kept:{preset} ",
                err,
            )
            self.assertTrue(os.path.isdir(preset))
            rc, so, err = _stubs.run_cli(
                ["pred", "--mode", "off", "--pdbdir", in_dir, "--out", os.path.join(tmp, "s"), "--det", "1"], kept
            )
            self.assertEqual(rc, 0, err)
            self.assertRegex(
                err, r"(?m)^\[af2ig-opt stock\] ENV-CLEAN ok: absent=AF2IG_OPT,JAX_COMPILATION_CACHE_DIR,\S+ "
            )
            self.assertNotIn("levers_off=", err)
            self.assertNotIn(" jit=", err)
            self.assertNotIn("state=on", err)
            self.assertIn("stripped=", err)
            self.assertIn("JAX_COMPILATION_CACHE_DIR", err.split("stripped=")[1].split()[0])

    def test_pred_fast_flash_attn_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            tree, env = _stubs.make_tree(tmp)
            in_dir, _ = _stubs.inputs(tmp, 2)
            out = os.path.join(tmp, "o")
            rc, _, err = _stubs.run_cli(["pred", "--mode", "fast", "--pdbdir", in_dir, "--out", out], env)
            self.assertEqual(rc, 0, err)
            self.assertIn(
                "ACTIVE mode=fast route=cli line=-fast -precompile 6 -subbatch 128 -flash_attn "
                "-fused_triattn -fused_trimul -opm_reassoc -tmpl_pointwise_sub 8192 -program_cache "
                "<programs> -prefetch 2 -overlap_output 1 "
                "levers=L6,L1,U1,L7,L9,L8,L10,L11,L12,L18,L19,L13,L15,L16,ccache precompile=6 jit=on:",
                err,
            )
            self.assertIn("partial=none", err)
            self.assertEqual(
                sorted(
                    l.split(" name=")[1].split()[0] for l in err.splitlines() if " state=on " in l and "arm=fast" in l
                ),
                sorted(
                    [
                        "L6", "L1", "U1", "L7", "L9", "L8", "L10", "L11", "L12", "L18", "L19", "L13",
                        "L15", "L16", "ccache",
                    ]
                ),
            )
            self.assertIn(
                "LEVER name=L9 state=on impl=subbatch_policy origin=core strategy=F7.chunked_eval flag=-subbatch "
                "arm=fast "
                "evidence=argv:_-subbatch;_subbatch_record(s):_2_compiled_length(s)_at_128_rows_per_chunk_(stock_4;_source_requested;_opt_core.jax_design.subbatch_policy)",
                err,
            )
            self.assertIn(
                "evidence=argv:_-fused_triattn;_fused_triattn_census_(1_record(s)):_4_TriangleAttention_call(s)_traced_onto_the_block_fpf_pallas_f32_(origin_core),_0_left_on_the_stock_body_(reasons:_none);_precision=tf32;_tiles=own:9.0",
                err,
            )
            self.assertIn(
                " "
                "evidence=argv:_-fused_trimul;_fused_trimul_census_(1_record(s)):_4_TriangleMultiplication_call(s)_traced_onto_the_block_fpf_pallas_f32_(origin_core),_0_left_on_the_stock_body_(reasons:_none);_precision=tf32;_tiles=own:9.0",
                err,
            )
            rc, _, err = _stubs.run_cli(
                ["pred", "--mode", "fast", "--pdbdir", in_dir, "--out", os.path.join(tmp, "o3")],
                dict(env, STUB_FUSED_UNEXPECTED="c_not_multiple_of_16"),
            )
            self.assertEqual(rc, 0, err)
            self.assertIn("slower: some TriangleAttention calls failed or unexpectedly used the original code", err)
            rc, _, err = _stubs.run_cli(
                ["pred", "--mode", "fast", "--pdbdir", in_dir, "--out", os.path.join(tmp, "o4")],
                dict(env, STUB_FUSED_SERVED="0"),
            )
            self.assertEqual(rc, 0, err)
            self.assertIn("slower: no TriangleAttention calls used the optimized code", err)
            rc, _, err = _stubs.run_cli(
                ["pred", "--mode", "fast", "--pdbdir", in_dir, "--out", os.path.join(tmp, "o5")],
                dict(env, STUB_FTRIMUL_SERVED="0"),
            )
            self.assertEqual(rc, 0, err)
            self.assertIn("slower: no TriangleMultiplication calls used the optimized code", err)
            self.assertIn(
                "evidence=argv:_-flash_attn;_flash_attn_census_(1_record(s)):_12_Attention_call(s)_traced_onto_the_kernel_pallas_attn_(origin_core),_4_left_on_the_stock_ops_(reasons:_no_pair_bias_x4);_min_tokens=0;_precision=tf32",
                err,
            )
            self.assertIn(
                "[af2ig-opt] LEVER name=L8 state=on impl=opt_core.pallas.serve.attention origin=core "
                "strategy=F1.flash_triatt flag=-flash_attn arm=fast evidence=",
                err,
            )
            rc, _, err = _stubs.run_cli(
                ["pred", "--mode", "fast", "--pdbdir", in_dir, "--out", os.path.join(tmp, "o2")],
                dict(env, STUB_FLASH_SERVED="0"),
            )
            self.assertEqual(rc, 0, err)
            self.assertIn(
                "WARNING: optimization L8 (-flash_attn) didn't fully run, so this run was slower: no Attention calls "
                "used the optimized code, and 16 used the original code (below_size_rule x16)",
                err,
            )
            self.assertIn(
                "LEVER name=L8 state=skipped "
                "reason=no_Attention_calls_used_the_optimized_code,_and_16_used_the_original_code_(below_size_rule_x16) "
                "impl=opt_core.pallas.serve.attention origin=core strategy=F1.flash_triatt flag=-flash_attn arm=fast",
                err,
            )
            rc, _, err = _stubs.run_cli(
                ["pred", "--mode", "fast", "--pdbdir", in_dir, "--out", os.path.join(tmp, "o6")],
                dict(env, STUB_FLASH_UNEXPECTED="bias_form"),
            )
            self.assertEqual(rc, 0, err)
            self.assertIn(
                "WARNING: optimization L8 (-flash_attn) didn't fully run, so this run was slower: some Attention "
                "calls failed or unexpectedly used the original code: {'bias_form': 1} (12 optimized)",
                err,
            )
            self.assertRegex(
                err,
                r"LEVER name=L8 state=skipped reason=some_Attention_calls_failed_or_unexpectedly_used_the_original_code:_\{'bias_form':_1\}_\(12_optimized\) impl=opt_core.pallas.serve.attention ",
            )
            self.assertIn("partial=L8 allow_partial=off", err)
            self.assertNotIn("LEVER name=L8 state=on", err)
            self.assertTrue(os.path.isfile(os.path.join(tmp, "o6", "out.sc")))


class TestStrategyIds(unittest.TestCase):
    def test_registry_strategies_have_the_lever_lines_form(self):
        from opt_core import report as core_report

        for lv, lever in registry.LEVERS.items():
            self.assertTrue(lever.strategy, lv)
            self.assertEqual(core_report.strategy_form(lever.strategy), lever.strategy)


class TestWeightsWarnAndRun(unittest.TestCase):
    """Test that weights differing from the pinned hash warn but run, and missing weights exit 3."""

    def test_pinned_not_pinned_missing(self):
        import hashlib

        with tempfile.TemporaryDirectory() as tmp:
            tree, env = _stubs.make_tree(tmp)
            env.pop("AF2IG_OPT_FORCE", None)
            in_dir, _ = _stubs.inputs(tmp, 1)
            wp = os.path.join(env["AF2_PARAMS"], "params", "params_model_1_ptm.npz")
            pinned12 = hashlib.sha256(open(wp, "rb").read()).hexdigest()[:12]
            rc, _, err = _stubs.run_cli(
                ["pred", "--mode", "exact", "--pdbdir", in_dir, "--out", os.path.join(tmp, "c")], env
            )
            self.assertEqual(rc, 0, err)
            self.assertIn(f"[af2ig-opt] weights=params_model_1_ptm.npz sha256={pinned12} (pinned)", err)
            self.assertNotIn("not pinned", err)
            with open(wp, "wb") as fh:
                fh.write(b"a user checkpoint of other bytes")
            other12 = hashlib.sha256(b"a user checkpoint of other bytes").hexdigest()[:12]
            rc, _, err = _stubs.run_cli(
                ["pred", "--mode", "exact", "--pdbdir", in_dir, "--out", os.path.join(tmp, "u")], env
            )
            self.assertEqual(rc, 0, err)
            self.assertIn("[af2ig-opt] ACTIVE mode=exact", err)
            self.assertEqual(
                err.count(
                    f"[af2ig-opt] weights sha256={other12} not pinned (expected {pinned12}). "
                    "Continuing with these weights."
                ),
                1,
                err,
            )
            self.assertTrue(os.path.exists(os.path.join(tmp, "u", "pdbs")))
            rc, _, err = _stubs.run_cli(["check", "--mode", "fast"], env)
            self.assertEqual(rc, 0, err)
            self.assertIn("weights=ok", err)
            self.assertIn(f"weights sha256={other12} not pinned", err)
            os.remove(wp)
            rc, _, err = _stubs.run_cli(
                ["pred", "--mode", "exact", "--pdbdir", in_dir, "--out", os.path.join(tmp, "m")], env
            )
            self.assertEqual(rc, 3, err)
            self.assertIn("[af2ig-opt] NOT ACTIVE: weights: ", err)
            self.assertIn("params_model_1_ptm.npz: not found", err)
            self.assertNotIn("Traceback", err)
            self.assertFalse(os.path.exists(os.path.join(tmp, "m", "pdbs")))


class TestEntryProbePassthrough(unittest.TestCase):
    def _env(self, tmp, *pythonpath):
        shim = os.path.join(tmp, "bin")
        os.makedirs(shim, exist_ok=True)
        with open(os.path.join(shim, "python"), "w") as fh:
            fh.write("#!/bin/bash\nexec %s -S \"$@\"\n" % sys.executable)
        os.chmod(os.path.join(shim, "python"), 0o755)
        env = {k: v for k, v in os.environ.items() if not k.startswith(("AF2IG_OPT", "PYTHON"))}
        env.update(
            PATH=shim + os.pathsep + env.get("PATH", ""),
            PYTHONPATH=os.pathsep.join(pythonpath),
            PYTHONDONTWRITEBYTECODE="1",
        )
        return env

    def _fake_package(self, tmp, name, body):
        d = os.path.join(tmp, name)
        os.makedirs(os.path.join(d, "af2ig_opt"))
        with open(os.path.join(d, "af2ig_opt", "__init__.py"), "w") as fh:
            fh.write(body)
        return d

    def _run(self, argv, env):
        import subprocess

        r = subprocess.run(argv, env=env, capture_output=True, text=True, cwd=_stubs.TREE)
        return r.returncode, r.stderr

    def test_probe_passthrough(self):
        import subprocess

        run_sh = os.path.join(_stubs.TREE, "run.sh")
        cfg = os.path.join(_stubs.TREE, "configs", "h100.env")
        with tempfile.TemporaryDirectory() as tmp:
            refusing = self._fake_package(
                tmp,
                "refusing",
                "import sys\n"
                "sys.stderr.write('[af2ig-opt] NOT ACTIVE: reason=a_refusal_raised_while_importing\\n')\n"
                "raise SystemExit(5)\n",
            )
            broken = self._fake_package(tmp, "broken", "raise RuntimeError('boom while importing af2ig_opt')\n")
            cases = [  # (PYTHONPATH dirs, exit code, required text, forbidden text)
                (
                    (refusing,),
                    5,
                    ["NOT ACTIVE: reason=a_refusal_raised_while_importing"],
                    ["package_missing", "Traceback"],
                ),
                ((broken,), 1, ["Traceback", "boom while importing af2ig_opt"], ["package_missing"]),
                ((tmp,), 3, ["[af2ig-opt] NOT ACTIVE: package_missing:af2ig_opt on "], ["Traceback"]),
            ]
            for paths, rc_want, present, absent in cases:
                env = self._env(tmp, *paths)
                for argv in (
                    ["bash", run_sh, "check", "--mode", "exact"],
                    ["bash", run_sh, "check", "--config", "h100", "--mode", "exact"],
                    ["bash", run_sh, "check", "--config", "a100", "--mode", "exact"],
                    ["bash", "-c", "source %s && echo SOURCED-OK" % cfg],
                ):
                    rc, err = self._run(argv, env)
                    self.assertEqual(rc, rc_want, (paths, argv, err))
                    for w in present:
                        self.assertIn(w, err, (paths, argv))
                    for w in absent:
                        self.assertNotIn(w, err, (paths, argv))
                    self.assertEqual(err.count("NOT ACTIVE"), 1 if rc_want in (3, 5) else 0, (paths, argv, err))


class TestCoreMissing(unittest.TestCase):
    """Test that entry points exit 3, without a traceback, if opt_core is missing or stale."""

    GATE = "[af2ig-opt] NOT ACTIVE: reason="

    def test_core_absent(self):
        import subprocess, sys

        with tempfile.TemporaryDirectory() as tmp:
            tree, env = _stubs.make_tree(tmp)
            in_dir, _ = _stubs.inputs(tmp, 1)
            env["PYTHONPATH"] = _stubs.OPT
            for verb in (
                ["check", "--mode", "exact"],
                ["pred", "--mode", "fast", "--pdbdir", in_dir, "--out", os.path.join(tmp, "o")],
                ["check", "--mode", "big"],
            ):
                rc, _, err = _stubs.run_cli(verb, env, no_site=True)
                self.assertEqual(rc, 3, (verb, err))
                self.assertIn(self.GATE + "core_missing:opt_core (requires opt_core >= v", err)
                self.assertNotIn("Traceback", err)
            e = env
            r = subprocess.run(
                [sys.executable, "-S", "-c", "from af2ig_opt import pairstack; pairstack.install(trimul=(256, 1473))"],
                env=e,
                capture_output=True,
                text=True,
            )
            self.assertEqual(r.returncode, 3, r.stderr)
            self.assertIn(self.GATE + "core_missing:opt_core", r.stderr)
            self.assertNotIn("Traceback", r.stderr)
            self.assertFalse(os.path.exists(os.path.join(tmp, "o", "pdbs")))

    def test_core_stale_or_unversioned(self):
        import subprocess, sys

        with tempfile.TemporaryDirectory() as tmp:
            tree, env = _stubs.make_tree(tmp)
            in_dir, _ = _stubs.inputs(tmp, 1)
            stale = _stubs.prepend_pythonpath(env, _stubs.shadow_core(tmp, "stale", version="0.2.5"))
            for verb in (
                ["check", "--mode", "exact"],
                ["pred", "--mode", "fast", "--pdbdir", in_dir, "--out", os.path.join(tmp, "o")],
                ["check", "--mode", "big"],
            ):
                rc, _, err = _stubs.run_cli(verb, stale)
                self.assertEqual(rc, 3, (verb, err))
                self.assertIn(self.GATE + "core_mismatch: requires opt_core >= v", err)
                self.assertIn("found v0.2.5 at ", err)
                self.assertNotIn("Traceback", err)
            r = subprocess.run(
                ["bash", os.path.join(_stubs.TREE, "run.sh"), "check", "--config", "h100", "--mode", "fast"],
                env=stale,
                capture_output=True,
                text=True,
            )
            self.assertEqual(r.returncode, 3, r.stderr)
            self.assertIn(self.GATE + "core_mismatch: requires opt_core >= v", r.stderr)
            self.assertNotIn("Traceback", r.stderr)
            self.assertEqual(r.stderr.count("NOT ACTIVE"), 1, r.stderr)
            r = subprocess.run(
                [sys.executable, "-c", "from af2ig_opt import pairstack; pairstack.install(trimul=(256, 1473))"],
                env=stale,
                capture_output=True,
                text=True,
                cwd=_stubs.OPT,
            )
            self.assertEqual(r.returncode, 3, r.stderr)
            self.assertIn(self.GATE + "core_mismatch", r.stderr)
            self.assertNotIn("Traceback", r.stderr)
            unversioned = _stubs.prepend_pythonpath(env, _stubs.shadow_core(tmp, "unversioned", strip_version=True))
            rc, _, err = _stubs.run_cli(["check", "--mode", "exact"], unversioned)
            self.assertEqual(rc, 3, err)
            self.assertIn(self.GATE + "core_mismatch: requires opt_core >= v", err)
            self.assertIn("found v? at ", err)
            self.assertNotIn("Traceback", err)
            self.assertFalse(os.path.exists(os.path.join(tmp, "o", "pdbs")))

    def test_older_core_passing_the_pin_but_lacking_a_module(self):
        import subprocess

        with tempfile.TemporaryDirectory() as tmp:
            tree, env = _stubs.make_tree(tmp)
            older = _stubs.prepend_pythonpath(env, _stubs.shadow_core(tmp, "older", drop=("precision",)))
            rc, _, err = _stubs.run_cli(["check", "--mode", "exact"], older)
            self.assertEqual(rc, 3, err)
            self.assertIn("[af2ig-opt] NOT ACTIVE: core_missing:opt_core.precision", err)
            self.assertNotIn("Traceback", err)
            r = subprocess.run(
                ["bash", os.path.join(_stubs.TREE, "run.sh"), "check", "--config", "h100", "--mode", "exact"],
                env=older,
                capture_output=True,
                text=True,
            )
            self.assertEqual(r.returncode, 3, r.stderr)
            self.assertIn("[af2ig-opt] NOT ACTIVE: core_missing:opt_core.precision", r.stderr)
            self.assertNotIn("Traceback", r.stderr)


class TestCorePin(unittest.TestCase):
    def test_pin_is_the_imported_core(self):
        pyproject = os.path.join(_stubs.TREE, "opt", "pyproject.toml")
        g = core_gates.core_pin_check(pyproject)
        self.assertTrue(g.ok, g.reason)
        pin = core_gates.core_pin(pyproject)
        self.assertLessEqual(
            core_gates.version_tuple(pin["version"]), core_gates.version_tuple(core_gates.imported_core()["version"])
        )
        self.assertEqual(pin["path"], "../../common/opt_core")


class TestPeakLinesCompleteness(unittest.TestCase):
    GIB = 2**30

    def test_a_record_without_the_value_is_counted_not_dropped(self):
        # A bool is not a byte count.
        recs = [
            {"kind": "design", "tag": "a", "peak_bytes_in_use": 2 * self.GIB},
            {"kind": "design", "tag": "b", "peak_bytes_in_use": None},
            {"kind": "design", "tag": "c"},
            {"kind": "design", "tag": "d", "peak_bytes_in_use": True},
        ]
        lines = report.peak_lines(recs)
        self.assertEqual(
            lines,
            [
                "[af2ig-opt] PEAK item=a inuse_gib=2.00",
                (
                    "[af2ig-opt] PEAK-NOTE scope=pass items=1 inuse_gib=2.00 source=peak_bytes_in_use reset=none "
                    "unread=3 reason=memory_stats_unavailable"
                ),
            ],
        )

    def test_no_design_record_is_named(self):
        self.assertEqual(
            report.peak_lines([{"kind": "proc_start"}, {"kind": "failed", "tag": "x"}]),
            [
                (
                    "[af2ig-opt] PEAK-NOTE scope=pass items=0 inuse_gib=0.00 source=peak_bytes_in_use "
                    "reset=none reason=no_design_record"
                )
            ],
        )
        self.assertEqual(
            report.peak_lines([]),
            [
                (
                    "[af2ig-opt] PEAK-NOTE scope=pass items=0 inuse_gib=0.00 source=peak_bytes_in_use "
                    "reset=none reason=no_design_record"
                )
            ],
        )
