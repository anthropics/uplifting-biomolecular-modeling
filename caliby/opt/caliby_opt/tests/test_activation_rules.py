"""Tests for mode activation, installed-file state checks and the import overlay."""

import contextlib
import importlib.util
import os
import tempfile
import sys
import types
import unittest
from unittest import mock

from .. import ActivationError, activate, modes, overlay, report, stack, tree
from .._core_gate import version_tuple
from ._fixtures import FakeSitePackages, kit_sources

without_protpardelle = mock.patch.object(
    importlib.util,
    "find_spec",
    lambda name, *args, find=importlib.util.find_spec: None if name == "protpardelle" else find(name, *args),
)

GPU_STUB = {
    "available": True,
    "name": "stub",
    "sm": "9.0",
    "memory_gb": 80,
    "torch": "2.6.0+cu124",
    "cuda": "12.4",
    "reason": None,
}
NO_GPU = {"available": False, "name": None, "sm": None, "reason": "no CUDA device", "torch": "0", "cuda": None}


def _stub_gates(monkey_stack):
    monkey_stack.enter_context(
        mock.patch.object(
            stack,
            "check_pins_detail",
            lambda: (
                [],
                {"caliby": {"pinned": True, "source": "stub"}, "protpardelle": {"pinned": True, "source": "stub"}},
            ),
        )
    )
    monkey_stack.enter_context(
        mock.patch.object(
            stack, "weights_gate", lambda variant, p=None, env=None, ckpt=None: (None, {"stub": True, "ckpt": ckpt})
        )
    )
    monkey_stack.enter_context(mock.patch.object(stack, "compiler", lambda: "/usr/bin/cc"))
    # Pretend the installed tree matches the pinned upstream hash.
    monkey_stack.enter_context(
        mock.patch.object(tree, "digest", lambda: (stack.pins()["tree_digest_upstream"]["sha256"], {}))
    )


class TestTreeState(unittest.TestCase):
    def setUp(self):
        self.sp = FakeSitePackages()

    def tearDown(self):
        self.sp.close()

    def test_states(self):
        self.assertEqual(stack.tree_state(), "stock")
        self.sp.set_state("exact")
        self.assertEqual(stack.tree_state(), "exact")
        f = stack.installed_files()
        self.assertEqual(f["api.py"]["state"], "addon")
        self.assertEqual(f["protpardelle_core_models.py"]["state"], "addon")
        self.sp.corrupt("api.py")
        self.assertEqual(stack.tree_state(), "unknown")
        self.sp.set_state("stock")
        self.sp.set_state("exact")
        stock, addon = kit_sources()
        import shutil

        shutil.copyfile(stock["potts.py"], self.sp.path_of("potts.py"))
        self.assertEqual(stack.tree_state(), "mixed")

    @without_protpardelle
    def test_exact_without_protpardelle_package(self):
        self.sp.close()
        sp2 = FakeSitePackages(with_protpardelle=False)
        try:
            sp2.set_state("exact")
            self.assertEqual(stack.installed_files()["protpardelle_core_models.py"]["state"], "package-absent")
            self.assertEqual(stack.tree_state(), "exact")
            sp2.set_state("stock")
            self.assertEqual(stack.tree_state(), "stock")
        finally:
            sp2.close()
            self.sp = FakeSitePackages()

    def test_touched_set_and_digest_trees(self):
        ours = set(stack.TOUCHED.values())
        self.assertIn(("caliby", "data/preprocessing/atomworks/clean_pdbs.py"), ours)
        self.assertEqual(stack.installed_files()["clean_pdbs.py"]["state"], "upstream")
        self.assertEqual(stack.DIGEST_TREES, ("caliby", "chroma", "protpardelle"))
        d1, per = stack.tree_digest()
        self.assertEqual(sorted(per), sorted(stack.DIGEST_TREES))
        self.assertTrue(all(per[t]["n_files"] > 0 for t in ("caliby", "chroma")), per)
        self.assertEqual(tree.digest()[0], d1)
        self.sp.set_state("exact")
        self.assertNotEqual(stack.tree_digest()[0], d1)
        self.sp.set_state("stock")
        self.assertEqual(stack.tree_digest()[0], d1)
        for m in ("caliby", "chroma", "protpardelle"):
            self.assertNotIn(m, sys.modules)

    def test_never_replaced_file_changed_is_neither_stock_nor_exact(self):
        self.sp.corrupt("clean_pdbs.py")
        self.assertEqual(stack.tree_state(), "unknown")
        self.sp.set_state("exact")
        self.assertEqual(stack.tree_state(), "exact")
        self.sp.corrupt("clean_pdbs.py")
        self.assertEqual(stack.tree_state(), "unknown")
        self.sp.set_state("stock")
        self.assertEqual(stack.tree_state(), "stock")


class TestOverlay(unittest.TestCase):
    """Tests for the import hook that loads kit files under upstream module names."""

    def setUp(self):
        self.sp = FakeSitePackages()
        overlay.uninstall()

    def tearDown(self):
        overlay.uninstall()
        self.sp.close()

    def test_plan_names_the_row_files_and_their_digests_prove(self):
        plan = overlay.plan()
        stock_src, addon = kit_sources()
        self.assertEqual(sorted(e["file"] for e in plan.values()), sorted(addon))
        self.assertNotIn("protpardelle.sample", plan)
        self.assertEqual(overlay.plan(mode="off"), {})
        self.assertNotIn("caliby.data.preprocessing.atomworks.clean_pdbs", plan)
        self.assertEqual(plan["caliby.api"]["path"], addon["api.py"])
        self.assertEqual(plan["chroma.layers.complexity"]["file"], "complexity.py")
        self.assertEqual(plan["protpardelle.core.models"]["file"], "protpardelle_core_models.py")
        self.assertEqual(overlay.missing(plan), [])
        bad = overlay.missing(
            dict(plan, **{"caliby.api": dict(plan["caliby.api"], path=plan["caliby.api"]["path"] + ".missing")})
        )
        self.assertEqual(len(bad), 1)
        self.assertTrue(bad[0].startswith("api.py: missing at "), bad)

    @without_protpardelle
    def test_protpardelle_pair_planned_only_when_the_package_is_installed(self):
        self.sp.close()
        sp2 = FakeSitePackages(with_protpardelle=False)
        try:
            plan = overlay.plan()
            self.assertNotIn("protpardelle.core.models", plan)
            self.assertIn("caliby.api", plan)
            self.assertEqual(len(plan), 6)
        finally:
            sp2.close()
            self.sp = FakeSitePackages()

    def test_finder_serves_the_kit_files_and_passes_everything_else(self):
        fnd = overlay.install(overlay.plan())
        self.assertIs(sys.meta_path[0], fnd)
        self.assertIs(overlay.install(overlay.plan()), fnd)
        stock_src, addon = kit_sources()
        spec = importlib.util.find_spec("caliby.api")
        # `__file__` is the installed path, since api.py reads configs/ next to it.
        self.assertEqual((spec.origin, spec.loader.path), (self.sp.path_of("api.py"), addon["api.py"]))
        self.assertEqual(
            importlib.util.find_spec("caliby.model.seq_denoiser.denoisers.seq_design.potts").loader.path,
            addon["potts.py"],
        )
        spec = importlib.util.find_spec("caliby.data.preprocessing.atomworks.clean_pdbs")
        self.assertEqual(os.path.realpath(spec.origin), os.path.realpath(self.sp.path_of("clean_pdbs.py")))
        self.assertNotIsInstance(spec.loader, overlay._Loader)
        self.assertEqual(stack.tree_state(), "stock")
        self.assertTrue(overlay.uninstall())
        self.assertNotIn(fnd, sys.meta_path)

    def test_loader_executes_the_file_under_the_planned_name_without_bytecode(self):
        d = tempfile.mkdtemp()
        src = os.path.join(d, "impl.py")
        with open(src, "w") as fh:
            fh.write("VALUE = 41 + 1\n")
        with open(src, "a") as fh:
            fh.write("import os\nHERE = os.path.dirname(os.path.abspath(__file__))\n")
        installed = os.path.join(d, "site", "pkg", "impl.py")
        name = "caliby_opt_overlay_probe.mod"
        sys.modules.setdefault("caliby_opt_overlay_probe", types.ModuleType("caliby_opt_overlay_probe")).__path__ = []
        fnd = overlay.OverlayFinder(
            {name: {"file": "impl.py", "path": src, "installed": installed, "sha256": stack.sha256_file(src)}}
        )
        sys.meta_path.insert(0, fnd)
        try:
            mod = importlib.import_module(name)
            self.assertEqual(
                (mod.VALUE, mod.__file__, mod.__spec__.origin, mod.HERE),
                (42, installed, installed, os.path.dirname(installed)),
            )
            self.assertEqual(mod.__spec__.loader.get_filename(name), src)  # Tracebacks name the kit file.
            self.assertEqual(overlay.source_of(mod), src)
            self.assertEqual(fnd.served, {name: src})
            self.assertFalse(os.path.isdir(os.path.join(d, "__pycache__")))
        finally:
            sys.meta_path.remove(fnd)
            sys.modules.pop(name, None)
            sys.modules.pop("caliby_opt_overlay_probe", None)

    def test_install_refused_after_a_lever_module_is_imported(self):
        sys.modules["chroma.layers.complexity"] = types.ModuleType("chroma.layers.complexity")
        try:
            with self.assertRaises(overlay.OverlayError) as cm:
                overlay.install(overlay.plan())
            self.assertIn("chroma.layers.complexity is already imported", str(cm.exception))
        finally:
            del sys.modules["chroma.layers.complexity"]

    def test_exit_state_is_what_the_loaded_modules_are(self):
        self.assertEqual(overlay.exit_state("off"), "stock")
        plan = overlay.plan()
        overlay.install(plan)
        self.assertEqual(overlay.exit_state("exact"), "exact")
        import importlib.machinery

        m = types.ModuleType("caliby.api")
        m.__file__ = self.sp.path_of("api.py")
        m.__spec__ = importlib.machinery.ModuleSpec(
            "caliby.api", overlay._Loader("caliby.api", plan["caliby.api"]["path"]), origin=m.__file__
        )
        sys.modules["caliby.api"] = m
        try:
            self.assertEqual(overlay.exit_state("exact"), "exact")
            self.assertTrue(overlay.loaded()["caliby.api"]["ok"])
            m.__spec__ = importlib.machinery.ModuleSpec(
                "caliby.api", importlib.machinery.SourceFileLoader("caliby.api", m.__file__), origin=m.__file__
            )
            self.assertEqual(overlay.exit_state("exact"), "mixed")
            overlay.uninstall()
            self.assertEqual(overlay.exit_state("off"), "stock")
            m.__spec__ = importlib.machinery.ModuleSpec(
                "caliby.api", overlay._Loader("caliby.api", plan["caliby.api"]["path"]), origin=m.__file__
            )
            self.assertEqual(overlay.exit_state("off"), "mixed")
        finally:
            del sys.modules["caliby.api"]


class TestRefusals(unittest.TestCase):
    def setUp(self):
        self.sp = FakeSitePackages()
        self.ctx = contextlib.ExitStack()
        _stub_gates(self.ctx)
        activate._REPORT = None
        overlay.uninstall()
        self.env = dict(os.environ)
        for k in list(os.environ):
            if k.startswith(stack.STOCK_ABSENT_PREFIXES):
                del os.environ[k]

    def tearDown(self):
        self.ctx.close()
        overlay.uninstall()
        self.sp.close()
        activate._REPORT = None
        os.environ.clear()
        os.environ.update(self.env)

    def test_exact_on_the_pinned_tree_would_activate(self):
        rep = activate.check("fast", "single", need_gpu=False)
        self.assertFalse(rep["would_refuse"], rep["reason"])
        self.assertEqual(
            (rep["tree_state"], rep["site_packages_state"], rep["row_label"]), ("exact", "stock", "single")
        )
        self.assertEqual(rep["switches"]["CALIBY_X_CLEAN"], "0")
        self.assertEqual(rep["overlay"]["caliby.api"]["file"], "api.py")
        self.assertEqual(
            rep["overlay"]["caliby.api"]["path"], os.path.join("opt", "forward", stack.KIT_ADDON, "fast", "api.py")
        )
        self.assertEqual(len(rep["overlay"]), 8)
        self.assertNotIn("staged", rep)
        self.assertIsNone(overlay.installed())
        core = rep["opt_core"]
        self.assertTrue(core["ok"], core)
        self.assertGreaterEqual(version_tuple(core["version"]), version_tuple(core["pinned"]["version"]))
        rep = activate.check("fast", "single", clean_workers=4, need_gpu=False)
        self.assertEqual(rep["row_label"], "single, parallel cleaning")
        self.assertEqual(rep["switches"]["CALIBY_X_CLEAN"], "loader")

    def test_both_modes_refused_on_a_patched_tree(self):
        for state in ("exact",):
            self.sp.set_state(state)
            for mode in ("off", "fast"):
                rep = activate.check(mode, "single", need_gpu=False)
                self.assertTrue(rep["would_refuse"], (state, mode))
                self.assertTrue(rep["reason"].startswith("These installed files are missing or differ"), rep["reason"])
                self.assertIn(tree.REINSTALL, rep["reason"])
                self.assertIn("caliby/api.py", rep["reason"])
        self.sp.corrupt("clean_pdbs.py")
        self.assertIn("atomworks/clean_pdbs.py", activate.check("fast", "single", need_gpu=False)["reason"])

    def test_kit_file_missing_refused(self):
        import shutil

        fake_fast = tempfile.mkdtemp()
        for name, src in kit_sources()[1].items():
            if name == "potts.py":
                continue
            shutil.copyfile(src, os.path.join(fake_fast, name))
        with mock.patch.object(overlay, "overlay_dir", lambda: fake_fast):
            rep = activate.check("fast", "single", need_gpu=False)
        self.assertTrue(rep["would_refuse"])
        self.assertIn("caliby_opt is incomplete", rep["reason"])
        self.assertIn("potts.py: missing at ", rep["reason"])
        with mock.patch.object(overlay, "overlay_dir", lambda: fake_fast):
            off = activate.check("off", "single", need_gpu=False)
        self.assertFalse(off["would_refuse"])
        self.assertEqual(off["overlay"], {})

    def test_core_pin_is_gate_zero(self):
        """Check that check() and enable() exit with code 3 if opt_core is too old or missing."""
        import contextlib
        import io
        from .. import _core_gate

        real = _core_gate.installed_core()
        pin = stack.core_gate()["pinned"]
        self.assertGreaterEqual(version_tuple(real["version"]), version_tuple(pin["version"]))
        stale = dict(real, version="0.2.5")
        for core, want in (
            (
                lambda: stale,
                (
                    f"[{stack.TAG}] NOT ACTIVE: reason=core_mismatch: requires opt_core >= v{pin['version']} at "
                    f"{pin['path']}, found v0.2.5 at "
                ),
            ),
            (
                lambda: None,
                (
                    f"[{stack.TAG}] NOT ACTIVE: reason=core_missing:opt_core (requires opt_core >= v{pin['version']} "
                    f"at {pin['path']}, but opt_core was not found on sys.path)"
                ),
            ),
        ):
            with mock.patch.object(_core_gate, "installed_core", core), mock.patch.object(modes, "resolve") as resolve:
                for call in (
                    lambda m: activate.check(m, "single", need_gpu=False),
                    lambda m: activate.enable(m, "single"),
                    lambda m: activate.enable(m, "single", strict=True),
                ):
                    for mode in ("off", "fast"):
                        err = io.StringIO()
                        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as cm:
                            call(mode)
                        self.assertEqual(cm.exception.code, 3)
                        self.assertEqual(err.getvalue().count("NOT ACTIVE"), 1, err.getvalue())
                        self.assertTrue(err.getvalue().startswith(want), (err.getvalue(), want))
                        self.assertIsNone(activate._REPORT)
                resolve.assert_not_called()

    def test_exact_on_single_resolves_as_off_and_ensemble32_under_exact_and_fast(self):
        with mock.patch.dict(os.environ, {"CALIBY_OPT": "exact"}), mock.patch("opt_core.lost.as_off") as warn:
            rep = activate.check("exact", "single", need_gpu=False)
        self.assertEqual(
            (rep["would_refuse"], rep["mode"], rep["row_label"], rep["switches"]), (False, "off", None, {})
        )
        warn.assert_called_once()
        rep = activate.check("exact", "ensemble32", need_gpu=False)
        self.assertEqual((rep["row_label"], rep["tier"]), ("ensemble", 1))
        activate._REPORT = None
        rep = activate.check("fast", "ensemble32", need_gpu=False)
        self.assertEqual(
            (rep["would_refuse"], rep["row_label"], rep["tier"], rep["row_source"]),
            (False, "ensemble", 2, "modes.py:ensemble32"),
        )

    def test_off_with_a_switch_in_env_refused(self):
        os.environ["CALIBY_X_LCP"] = "1"
        rep = activate.check("off", "single", need_gpu=False)
        self.assertTrue(rep["would_refuse"])
        self.assertIn("CALIBY_X_LCP", rep["reason"])
        del os.environ["CALIBY_X_LCP"]
        os.environ["CALIBY_OPT"] = "exact"
        rep = activate.check("off", "single", need_gpu=False)
        self.assertIn("CALIBY_OPT", rep["reason"])

    def test_exact_switch_conflict_refused(self):
        os.environ["CALIBY_X_LCP"] = "0"
        rep = activate.check("fast", "single", need_gpu=False)
        self.assertTrue(rep["would_refuse"])
        self.assertIn("CALIBY_X_LCP", rep["reason"])
        os.environ["CALIBY_X_LCP"] = "1"
        rep = activate.check("fast", "single", need_gpu=False)
        self.assertFalse(rep["would_refuse"], rep["reason"])
        self.assertEqual((rep["row_label"], rep["switches"]["CALIBY_X_LCP"]), ("single", "1"))
        self.assertNotIn("lcp_kernel", rep)
        self.assertIn("CALIBY_X_LCP", rep["levers_applied"])

    def test_exact_kit_switch_outside_the_row_refused(self):
        os.environ["CALIBY_X_TIED_DET"] = "1"
        rep = activate.check("fast", "single", need_gpu=False)
        self.assertTrue(rep["would_refuse"])
        self.assertIn("cannot be used in fast mode", rep["reason"])
        self.assertEqual(rep["switches_extra_in_env"], {"CALIBY_X_TIED_DET": "1"})
        rep = activate.check("fast", "single", need_gpu=False, env={})
        self.assertFalse(rep["would_refuse"], rep["reason"])
        rep = activate.check("exact", "ensemble32", need_gpu=False)
        self.assertFalse(rep["would_refuse"], rep["reason"])

    def test_target_gpu_is_reported_never_refused(self):
        os.environ[stack.ENV_TARGET_GPU] = "H100"
        other = {
            "available": True,
            "name": "NVIDIA A100-SXM4-80GB",
            "sm": "8.0",
            "memory_gb": 79.2,
            "torch": "2.6.0+cu124",
            "cuda": "12.4",
            "reason": None,
        }
        pinned_triton = mock.patch.object(
            stack, "dist_version", lambda name: {"triton": stack.pins()["pinned_stack"]["triton"]}.get(name)
        )
        with mock.patch.object(stack, "gpu_info", lambda: other), pinned_triton:
            rep = activate.check("fast", "single")
        self.assertFalse(rep["would_refuse"], rep["reason"])
        self.assertEqual(rep["target_gpu"], "H100")
        self.assertIn(
            "MODEL_OPT_TARGET_GPU is H100, but this GPU is NVIDIA A100-SXM4-80GB (compute capability 8.0, 79.2 GB)",
            rep["target_gpu_note"],
        )
        self.assertIn("This does not stop the run.", rep["target_gpu_note"])
        self.assertIn(
            " target_gpu=H100 MISMATCH: MODEL_OPT_TARGET_GPU is H100, but this GPU is NVIDIA A100-SXM4-80GB",
            report.check_line(rep),
        )
        h100 = dict(other, name="NVIDIA H100 80GB HBM3", sm="9.0")
        with mock.patch.object(stack, "gpu_info", lambda: h100), pinned_triton:
            rep = activate.check("fast", "single")
        self.assertIsNone(rep["target_gpu_note"])
        self.assertIn(" target_gpu=H100 -> ready to run", report.check_line(rep))
        self.assertIsNone(activate.target_gpu_note(None, h100))
        self.assertIsNone(activate.target_gpu_note("H100", {"name": None}))

    def test_a_kit_mode_names_a_missing_gpu_or_compiler(self):
        with mock.patch.object(stack, "gpu_info", lambda: NO_GPU):
            rep = activate.resolve_report("fast", "single", dry_run=False)
            self.assertFalse(rep["would_refuse"], rep["reason"])
            with mock.patch("opt_core.lost.go_on") as warn:
                activate.check("fast", "single")
            self.assertEqual(set(warn.call_args[0][2].values()), {activate.NO_GPU})
        with mock.patch.object(stack, "compiler", lambda: None):
            rep = activate.check("fast", "single", need_gpu=False)
            self.assertFalse(rep["would_refuse"], rep["reason"])
            self.assertEqual(len(rep["notes"]), 1)
            self.assertTrue(
                rep["notes"][0].startswith("no C compiler on PATH: runs will be slower unless"), rep["notes"]
            )
            self.assertTrue(report.check_line(rep).split(" -> ")[0].endswith("notes=" + rep["notes"][0]))
        rep = activate.check("fast", "single", need_gpu=False)
        self.assertEqual((rep["notes"], report.notes_part(rep)), ([], ""))
        gpu = {
            "available": True,
            "name": "NVIDIA L40S",
            "sm": "8.9",
            "memory_gb": 44.4,
            "torch": "2.7.1+cu126",
            "cuda": "12.6",
            "reason": None,
        }
        with mock.patch.object(stack, "dist_version", lambda name: {"triton": "3.3.1"}.get(name)):
            notes = activate.environment_notes(
                {"levers_applied": ["CALIBY_X_LCP"], "compiler": "/usr/bin/cc", "gpu": gpu}, stack.pins()
            )
        self.assertEqual(
            notes,
            [
                "torch is 2.7.1+cu126 but caliby_opt was tested with 2.6.0+cu124",
                "triton is 3.3.1 but caliby_opt was tested with 3.2.0",
            ],
        )
        with mock.patch.object(stack, "dist_version", lambda name: {"triton": "3.2.0"}.get(name)):
            self.assertEqual(
                activate.environment_notes(
                    {
                        "levers_applied": ["CALIBY_X_LCP"],
                        "compiler": "/usr/bin/cc",
                        "gpu": dict(gpu, torch="2.6.0+cu124"),
                    },
                    stack.pins(),
                ),
                [],
            )

    def test_unknown_mode_variant(self):
        self.assertIn(
            "unknown mode 'turbo' (expected off|exact|fast)",
            activate.check("turbo", "single", need_gpu=False)["reason"],
        )
        self.assertIn("unknown variant", activate.check("exact", "e32", need_gpu=False)["reason"])
        with self.assertRaises(ValueError):
            os.environ["CALIBY_VARIANT"] = "ensemble32"
            activate.check("fast", "single", need_gpu=False)

    def test_late_activation_refused_by_name(self):
        sys.modules["caliby.api"] = types.ModuleType("caliby.api")
        try:
            rep = activate.resolve_report("fast", "single", dry_run=False, need_gpu=False)
            self.assertTrue(rep["would_refuse"])
            self.assertIn("caliby.api is already imported", rep["reason"])
            with self.assertRaises(activate.ActivationError):
                activate.enable("fast", "single")
        finally:
            del sys.modules["caliby.api"]

    def test_enable_off_then_exact_refused_and_lines(self):
        with mock.patch.object(stack, "gpu_info", lambda: NO_GPU):
            digest = stack.pins()["tree_digest_upstream"]["sha256"]
            with mock.patch.object(tree, "digest", lambda: (digest, {})):
                with mock.patch.object(report, "say") as say:
                    rep = activate.enable("off", "single")
                    self.assertFalse(rep["active"])
                    self.assertEqual(rep["mode"], "off")
                    line = say.call_args[0][0]
                    self.assertTrue(line.startswith("[caliby-opt] STOCK mode=off"), line)
                    self.assertIn("switches=none", line)
                    self.assertEqual(activate.enable("off", "single"), rep)
                    with self.assertRaises(activate.ActivationError):
                        activate.enable("fast", "single")
                    self.assertIn("already using", say.call_args[0][0])
                    self.assertEqual(activate.status()["mode"], "off")

    def test_modules_exit_is_fail_closed(self):
        """Check that the exit code becomes 3 if a loaded optimized module is not the kit's file."""
        import importlib.machinery
        import io

        with mock.patch.object(stack, "gpu_info", lambda: GPU_STUB), mock.patch.object(report, "say"):
            rep = activate.enable("fast", "single")
        plan = overlay.plan()
        m = types.ModuleType("caliby.api")
        m.__file__ = self.sp.path_of("api.py")
        m.__spec__ = importlib.machinery.ModuleSpec(
            "caliby.api", importlib.machinery.SourceFileLoader("caliby.api", m.__file__), origin=m.__file__
        )
        sys.modules["caliby.api"] = m
        try:
            done = activate.completion(rep)
            self.assertEqual(
                (done["modules_state"], done["modules_expected"], done["modules_wrong"]),
                ("mixed", "exact", ["caliby.api"]),
            )
            buf = io.StringIO()
            with contextlib.redirect_stderr(buf):
                self.assertEqual(activate.modules_exit(0, done, 3), 3)
                self.assertEqual(activate.modules_exit(1, done, 3), 3)
            self.assertIn(
                "[caliby-opt] NOT ACTIVE: Python did not load the optimized version of caliby.api,", buf.getvalue()
            )
            m.__spec__ = importlib.machinery.ModuleSpec(
                "caliby.api", overlay._Loader("caliby.api", plan["caliby.api"]["path"]), origin=m.__file__
            )
            done = activate.completion(rep)
            self.assertEqual((done["modules_state"], done["modules_wrong"]), ("exact", []))
            self.assertEqual(activate.modules_exit(0, done, 3), 0)
        finally:
            del sys.modules["caliby.api"]

    def test_enable_exact_installs_the_overlay_exports_row_and_tally(self):
        with mock.patch.object(stack, "gpu_info", lambda: GPU_STUB):
            with mock.patch.object(report, "say") as say, mock.patch.object(
                report, "register_exit_tally", wraps=report.register_exit_tally
            ) as reg:
                rep = activate.enable("fast", "single")
        report.exit_owned()  # Let this test process decide its own exit code.
        self.assertTrue(rep["active"])
        self.assertIs(sys.meta_path[0], overlay.installed())
        self.assertEqual(importlib.util.find_spec("caliby.api").loader.path, kit_sources()[1]["api.py"])
        self.assertEqual(stack.tree_state(), "stock")
        self.assertEqual(rep["tree_digest"], stack.pins()["tree_digest_upstream"]["sha256"])
        self.assertEqual(os.environ["CALIBY_X_LCP"], "1")
        self.assertEqual(os.environ["CALIBY_X_BG_CIF"], "fork")
        reg.assert_called_once_with("fast", "exact")
        line = say.call_args[0][0]
        self.assertTrue(
            line.startswith(
                "[caliby-opt] ACTIVE mode=fast variant=single gpu=stub sm=9.0 stack=torch2.6.0-cu124-sm90 switches="
            ),
            line,
        )
        self.assertIn("switches=CALIBY_FAST_SAMPLER=2 CALIBY_FAST_POTTS_PARAMS=2", line)
        self.assertNotIn("target_gpu=", line)
        tally = report.exit_tally_line(1)
        self.assertTrue(
            tally.startswith("[caliby-opt] EXIT pid=1 mode=fast tree=exact touched_modules_loaded=0 "), tally
        )
        self.assertIn("CALIBY_X_LCP=1", tally)
        self.assertEqual(
            rep["levers_applied"],
            [
                "CALIBY_FAST_SAMPLER",
                "CALIBY_FAST_POTTS_PARAMS",
                "CALIBY_X_SPARSE_EXACT",
                "CALIBY_X_LCP",
                "CALIBY_X_BG_CIF",
                "CALIBY_X_MULTISEQ",
                "CALIBY_X_CIF_WORKERS",
            ],
        )
        self.assertEqual((rep["levers_fallback"], rep["levers_unavailable"], rep["partial"]), ([], [], False))
        self.assertNotIn("row_gate", rep)
        done = activate.completion(rep)
        self.assertEqual((done["levers_fallback"], done["fallback_reasons"], done["partial"]), ([], {}, False))
        self.assertEqual((done["exit_tally"]["mode"], done["exit_tally"]["tree_state"]), ("fast", "exact"))
        with mock.patch.object(
            report,
            "tally",
            lambda: {
                "mode": "fast",
                "lcp_kernel": "disabled('no triton')",
                "lost": {"CALIBY_X_CLEAN": "a test", "CALIBY_X_LCP": "no triton"},
                "switches": {},
            },
        ):
            done = activate.completion(rep)
        self.assertEqual((done["levers_fallback"], done["partial"]), (["CALIBY_X_LCP"], True))
        self.assertEqual(done["fallback_reasons"], {"CALIBY_X_LCP": "no triton"})
        with mock.patch.object(
            report,
            "tally",
            lambda: {
                "mode": "fast",
                "lcp_kernel": "available",
                "lost": {"CALIBY_X_CLEAN": "a test", "CALIBY_X_SPARSE_EXACT": "another"},
                "switches": {},
            },
        ):
            done = activate.completion(dict(rep, switches=modes.resolve("fast", "single", 4).env))
        self.assertEqual(done["levers_fallback"], ["CALIBY_X_SPARSE_EXACT", "CALIBY_X_CLEAN"])
        self.assertEqual(done["fallback_reasons"]["CALIBY_X_CLEAN"], "a test")
        self.assertTrue(done["partial"])

    def test_enable_exact_passes_the_row_flags(self):
        with mock.patch.object(stack, "gpu_info", lambda: GPU_STUB):
            with mock.patch.object(report, "say") as say:
                rep = activate.enable("fast", "single", clean_workers=8)
        self.assertEqual((os.environ["CALIBY_X_CLEAN"], os.environ["CALIBY_X_LCP"]), ("loader", "1"))
        self.assertEqual((rep["row_label"], rep["row_source"]), ("single, parallel cleaning", "modes.py:single/loader"))
        self.assertIn("CALIBY_X_CLEAN=loader", say.call_args[0][0])

    def test_digest_mismatch_is_not_stock_in_both_modes(self):
        for mode, gpu in (("off", NO_GPU), ("fast", GPU_STUB)):
            activate._REPORT = None
            with mock.patch.object(stack, "gpu_info", lambda: gpu), mock.patch.object(
                tree, "digest", lambda: ("0" * 64, {})
            ), mock.patch.object(report, "say") as say:
                with self.assertRaises(activate.ActivationError) as cm:
                    activate.enable(mode, "single")
            self.assertIn("(checksum 0000000000000000, expected", str(cm.exception), mode)
            self.assertIn("NOT ACTIVE: The installed caliby or protpardelle package differs", say.call_args[0][0], mode)
            self.assertIsNone(overlay.installed())

    def test_stack_key_is_the_shared_rule_and_the_pinned_key(self):
        from opt_core import jit_cache

        self.assertEqual(stack.stack_key(GPU_STUB), "torch2.6.0-cu124-sm90")
        self.assertEqual(stack.stack_key(GPU_STUB), jit_cache.key(version="2.6.0+cu124", cuda="12.4", cc="9.0"))
        self.assertTrue(
            stack.stack_key({"torch": None, "reason": "torch not importable: No module named 'torch'"}).startswith(
                "unknown:torch_not_importable__No_module_named"
            )
        )
        self.assertTrue(stack.stack_key({"torch": None}).startswith("unknown:"))


if __name__ == "__main__":
    unittest.main()
