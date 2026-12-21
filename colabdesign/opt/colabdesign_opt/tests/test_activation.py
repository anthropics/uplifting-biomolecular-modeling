"""Tests for enabling the kit via the API, environment variable and .pth autoload hook."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest

try:
    import pytest
except ImportError:  # Fallback for interpreters without pytest.
    from colabdesign_opt.tests import _noptest as pytest

from . import _stubs
import colabdesign_opt
from colabdesign_opt import _autoload, stack


def modes_levers(word):
    from colabdesign_opt import modes

    return list(modes.resolve(word).levers)


def fake_hoist(mp):
    """Stub `hoist_prev.install`, since the real one rejects the stub design model."""
    from colabdesign_opt import hoist_prev

    def install():
        from colabdesign.af.design import _af_design

        for n in hoist_prev.PATCHED:
            f = lambda self, *a, **k: None
            setattr(f, hoist_prev.MARKER, True)
            setattr(_af_design, n, f)
        return {"impl": hoist_prev.IMPL, "patched": list(hoist_prev.PATCHED), "already": False}

    mp.setattr(hoist_prev, "install", install)


def fake_kernel(mp):
    """Stub the kernel installers, since the stubbed packages have no Pallas kernel."""
    from colabdesign_opt import pallas
    from colabdesign_opt.kernels import trimul_fused

    def install():
        from colabdesign.af.alphafold.model import modules as CDM

        setattr(CDM.Attention, pallas.MARKER, True)
        return {
            "impl": "stand-in",
            "origin": "test",
            "scope": pallas.SCOPE,
            "expected_fallbacks": list(pallas.EXPECTED_FALLBACKS),
            "jax": None,
        }

    mp.setattr(pallas, "install", install)

    def install_trimul():
        from colabdesign.af.alphafold.model import modules as CDM

        if not hasattr(CDM, "TriangleMultiplication"):
            CDM.TriangleMultiplication = type("TriangleMultiplication", (), {})
        setattr(CDM.TriangleMultiplication, trimul_fused.MARKER, True)
        return {
            "impl": "stand-in",
            "origin": "test",
            "numerics": trimul_fused.NUMERICS,
            "expected_fallbacks": list(trimul_fused.EXPECTED_FALLBACKS),
            "jax": None,
        }

    mp.setattr(trimul_fused, "install", install_trimul)

    from colabdesign_opt.kernels import triatt_lever

    def install_triatt():
        from opt_core.counters import Ledger

        triatt_lever.LEDGER = Ledger(
            triatt_lever.LEVER,
            impl="triatt_attn@5tub5tub",
            origin="kit",
            min_tokens=0,
            expected=triatt_lever.EXPECTED_FALLBACKS,
        )
        A = sys.modules["colabdesign.af.alphafold.model.modules"].Attention
        setattr(A, triatt_lever.MARKER, True)
        A._ledger = triatt_lever.LEDGER
        return {"impl": triatt_lever.LEDGER.impl, "origin": "kit"}

    mp.setattr(triatt_lever, "install", install_triatt)

    from colabdesign_opt.kernels import layers_opm, layers_ln

    def install_opm():
        from colabdesign.af.alphafold.model import modules as CDM

        if not hasattr(CDM, "OuterProductMean"):
            CDM.OuterProductMean = type("OuterProductMean", (), {})
        setattr(CDM.OuterProductMean, layers_opm.MARKER, True)
        layers_opm._STATE["installed"] = True
        return {"lever": layers_opm.NAME, "impl": layers_opm.IMPL}

    mp.setattr(layers_opm, "install", install_opm)

    def install_ln():
        layers_ln._STATE["installed"] = True
        return {"lever": layers_ln.NAME, "impl": layers_ln.IMPL}

    mp.setattr(layers_ln, "install", install_ln)

    from colabdesign_opt.kernels import layers_transition

    def install_transition():
        layers_transition._STATE["installed"] = True
        return {"lever": layers_transition.NAME, "impl": layers_transition.IMPL}

    mp.setattr(layers_transition, "install", install_transition)

    from colabdesign_opt.kernels import proj_attn

    def install_proj():
        from opt_core.counters import Ledger

        proj_attn.LEDGER = Ledger(
            proj_attn.LEVER, impl=proj_attn.IMPL, origin="kit", expected=proj_attn.EXPECTED_FALLBACKS
        )
        A = sys.modules["colabdesign.af.alphafold.model.modules"].Attention
        setattr(A, proj_attn.MARKER, True)
        proj_attn._STATE["installed_on"] = A
        return {"impl": proj_attn.IMPL, "origin": "kit"}

    mp.setattr(proj_attn, "install", install_proj)


@unittest.skipUnless(_stubs.tree_present(), "release tree not present around the package")
@unittest.skipIf(
    "numpy" in _stubs.bindcraft_stack_missing(),
    "the stand-in model builds its arrays with numpy: pip install -e opt[test]",
)
class TestActivation(unittest.TestCase):
    def setUp(self):
        hidden = pytest.MonkeyPatch()
        self.addCleanup(hidden.undo)
        # Drop real modules imported by other tests.
        for name in [m for m in sys.modules if m.split(".")[0] in ("colabdesign", "jax")]:
            hidden.delitem(sys.modules, name)
        self.state = _stubs.StubState()
        self.state.restore()
        self.mp = pytest.MonkeyPatch()
        self.tmp = tempfile.mkdtemp(prefix="cd_opt_act_")
        self.site = _stubs.make_stub_stack(self.tmp)
        sys.path.insert(0, self.site)
        for k in ("COLABDESIGN_OPT", "AF_PALLAS_ATTN", "MODEL_OPT_TARGET_GPU"):
            self.mp.delenv(k, raising=False)
        self.mp.setenv("COLABDESIGN_OPT_HOME", _stubs.TREE)
        self.gpu = dict(_stubs.GPU)
        self.mp.setattr(stack, "nvidia_smi_probe", lambda: dict(self.gpu))
        self.mp.setenv("XDG_CACHE_HOME", os.path.join(self.tmp, "xdg"))  # Keep the compile cache out of ~/.cache.
        # Stub nvidia-smi, since the compile cache key includes its GPU name.
        self.mp.setenv("PATH", _stubs.nvidia_smi_stub(self.tmp) + os.pathsep + os.environ["PATH"])

    def tearDown(self):
        self.mp.undo()
        self.state.restore()

    def test_status_before(self):
        st = colabdesign_opt.status()
        self.assertFalse(st["active"])
        self.assertIn("has not run", st["reason"])

    def test_dry_run_and_gates(self):
        rep = stack.activate("fast", route="check", dry_run=True)
        self.assertTrue(rep["active"], rep.get("reason"))
        self.assertEqual(rep["route"], "check")
        self.assertTrue(rep["core"]["ok"])
        self.assertNotIn("levers_installed", rep)
        self.assertEqual(
            (rep["levers"], rep["arm"], rep["numerics_class"]),
            (
                [
                    "compilecache", "lowercache", "parcompile", "hoist_prev", "nosub", "nosub_fn", "trimul", "triatt",
                    "opm_fold", "ln", "proj", "transition", "txla",
                ],
                "kit",
                "precision",
            ),
        )
        self.assertFalse(colabdesign_opt.status()["active"])
        self.gpu = {}
        from colabdesign_opt import report

        rep = stack.activate("fast", route="check", dry_run=True)
        self.assertTrue(rep["active"], rep.get("reason"))
        # Optimizations in `fast` that need a GPU.
        self.assertEqual(
            list(rep["skipped"]),
            ["compilecache", "lowercache", "trimul", "triatt", "opm_fold", "ln", "proj", "transition", "txla"],
            rep["skipped"],
        )
        self.assertTrue(rep["skipped"]["trimul"].startswith("no_gpu: no GPU visible (nvidia-smi)"), rep["skipped"])
        self.assertEqual(rep["levers"], ["parcompile", "hoist_prev", "nosub", "nosub_fn"])
        self.assertIn(
            " levers=parcompile+hoist_prev+nosub+nosub_fn "
            "skipped=compilecache,lowercache,trimul,triatt,opm_fold,ln,proj,transition,txla arm=kit ",
            report.active_line(rep),
        )
        rep = stack.activate("exact", route="check", dry_run=True)
        self.assertTrue(rep["active"], rep.get("reason"))
        self.assertEqual(
            (list(rep["skipped"]), rep["levers"]), (["compilecache", "lowercache"], ["parcompile", "hoist_prev"])
        )
        self.gpu = dict(_stubs.GPU)
        rep = stack.activate("exact", route="check", dry_run=True)
        self.assertTrue(rep["active"], rep.get("reason"))
        self.assertEqual(
            (rep["mode"], rep["tier"], rep["numerics_class"], rep["levers"]),
            ("exact", 1, "exact", ["compilecache", "lowercache", "parcompile", "hoist_prev"]),
        )
        self.assertTrue(stack.activate("off", route="check", dry_run=True)["active"])

    def test_pin_refusal(self):
        site = _stubs.make_stub_stack(os.path.join(self.tmp, "other"), commit="0" * 40)
        sys.path.insert(0, site)
        rep = stack.activate("fast", route="check", dry_run=True)
        self.assertFalse(rep["active"])
        self.assertIn("installed from commit 000000000000", rep["reason"])
        with self.assertRaises(stack.ActivationError):
            stack.activate("fast", route="check", dry_run=True, strict=True)

    def test_core_gate_facts_on_the_record(self):
        rep = stack.activate("fast", route="check", dry_run=True)
        self.assertTrue(rep["active"], rep.get("reason"))
        self.assertTrue(rep["core"]["ok"])
        from colabdesign_opt import _core_gate

        self.assertLessEqual(
            _core_gate.version_tuple(rep["core"]["pinned"]["version"]),
            _core_gate.version_tuple(rep["core"]["installed"]["version"]),
        )
        self.mp.setattr(
            _core_gate, "installed_core", lambda: {"package_dir": "/x/opt_core", "root": "/x", "version": "0.0.0"}
        )
        rep = stack.activate("fast", route="check", dry_run=True)
        self.assertFalse(rep["active"])
        self.assertIn("core_mismatch", rep["reason"])
        self.assertIn("v0.0.0", rep["reason"])
        self.assertTrue(stack.activate("off", route="check", dry_run=True)["active"])

    def test_api_route_applies_once(self):
        fake_kernel(self.mp)
        fake_hoist(self.mp)
        rep = colabdesign_opt.enable("fast")
        # txla needs triatt's kernel, which the stub does not provide.
        self.assertTrue(rep["active"], rep.get("reason"))
        self.assertEqual(
            rep["levers_installed"],
            [
                "compilecache", "lowercache", "parcompile", "hoist_prev", "nosub", "nosub_fn", "trimul", "triatt",
                "opm_fold", "ln", "proj", "transition",
            ],
        )
        self.assertEqual(list(rep["skipped"]), ["txla"])
        self.assertTrue(rep["skipped"]["txla"].startswith("cannot_run: NeedsTriatt:"), rep["skipped"])
        self.assertEqual(rep["route"], "api")
        self.assertEqual(
            stack.kit_markers(),
            {
                "compilecache": True,
                "lowercache": True,
                "parcompile": True,
                "hoist_prev": True,
                "nosub": True,
                "nosub_fn": True,
                "trimul": True,
                "pallas": False,
                "triatt": True,
                "opm_fold": True,
                "ln": True,
                "proj": True,
                "transition": True,
                "txla": False,
            },
        )
        again = colabdesign_opt.enable("fast")
        self.assertEqual(
            again["levers_installed"],
            [
                "compilecache", "lowercache", "parcompile", "hoist_prev", "nosub", "nosub_fn", "trimul", "triatt",
                "opm_fold", "ln", "proj", "transition",
            ],
        )
        self.assertTrue(again["active"])
        other = colabdesign_opt.enable("off")
        self.assertFalse(other["active"])
        self.assertIn("already activated mode=fast", other["reason"])
        with self.assertRaises(colabdesign_opt.ActivationError):
            colabdesign_opt.enable("off", strict=True)
        self.assertEqual(
            colabdesign_opt.status()["levers_installed"],
            [
                "compilecache", "lowercache", "parcompile", "hoist_prev", "nosub", "nosub_fn", "trimul", "triatt",
                "opm_fold", "ln", "proj", "transition",
            ],
        )
        import colabdesign

        m = colabdesign.mk_afdesign_model(protocol="binder", use_multimer=True)
        # 108 target + 400 binder = 508 tokens.
        m.prep_inputs(_stubs.write_target(os.path.join(self.tmp, "t.pdb"), ("A",), 108), "A", 400)
        from colabdesign_opt import nosub

        b = nosub.builds()
        self.assertEqual((len(b), b[0]["tokens"], b[0]["grad"]["value"], b[0]["fn"]["value"]), (1, 508, None, None))
        self.assertTrue(b[0]["gate"].startswith("served"), b[0]["gate"])
        self.assertEqual(b[0]["policy"], {"grad": "kit", "fn": "kit"})
        self.assertEqual(len(b[0]["lines"]), 2)
        self.assertIn(" name=nosub_fn state=on ", b[0]["lines"][1])
        self.assertIsNone(m._model["runner"].config.model.global_config.subbatch_size)

    def test_exact_applies_its_two_levers(self):
        from colabdesign_opt import report

        fake_kernel(self.mp)
        fake_hoist(self.mp)
        rep = colabdesign_opt.enable("exact", strict=True)
        self.assertTrue(rep["active"], rep.get("reason"))
        self.assertEqual(
            (rep["mode"], rep["tier"], rep["numerics_class"], rep["levers"], rep["levers_installed"]),
            (
                "exact",
                1,
                "exact",
                ["compilecache", "lowercache", "parcompile", "hoist_prev"],
                ["compilecache", "lowercache", "parcompile", "hoist_prev"],
            ),
        )
        self.assertEqual(
            stack.kit_markers(),
            {
                "compilecache": True,
                "lowercache": True,
                "parcompile": True,
                "hoist_prev": True,
                "nosub": False,
                "nosub_fn": False,
                "trimul": False,
                "pallas": False,
                "triatt": False,
                "opm_fold": False,
                "ln": False,
                "proj": False,
                "transition": False,
                "txla": False,
            },
        )
        from colabdesign_opt import compilecache_jax, hoist_prev

        self.assertTrue(
            compilecache_jax.evidence()["dir"].startswith(os.path.join(self.tmp, "xdg", "colabdesign_opt", "pcc")),
            compilecache_jax.evidence(),
        )
        self.assertEqual(hoist_prev.evidence()["patched"], ["_recycle", "run"])
        stack.reset_for_tests()
        self.mp.undo()
        self.mp.setenv("COLABDESIGN_OPT_HOME", _stubs.TREE)
        self.mp.setattr(stack, "nvidia_smi_probe", lambda: dict(self.gpu))
        self.mp.setenv("XDG_CACHE_HOME", os.path.join(self.tmp, "xdg"))
        self.mp.setenv("PATH", _stubs.nvidia_smi_stub(self.tmp) + os.pathsep + os.environ["PATH"])
        rep = colabdesign_opt.enable("exact")
        self.assertTrue(rep["active"], rep.get("reason"))
        self.assertEqual(
            (rep["levers"], list(rep["skipped"])), (["compilecache", "lowercache", "parcompile"], ["hoist_prev"])
        )
        self.assertTrue(rep["skipped"]["hoist_prev"].startswith("cannot_run: HoistPrevError: "), rep["skipped"])
        self.assertIn("does not define `_recycle`", rep["skipped"]["hoist_prev"])
        self.assertIn(" levers=compilecache+lowercache+parcompile skipped=hoist_prev arm=kit ", report.active_line(rep))
        stack.reset_for_tests()
        with self.assertRaises(colabdesign_opt.ActivationError) as cm:
            colabdesign_opt.enable("turbo", strict=True)
        self.assertIn(
            "unknown mode 'turbo' (expected off|exact|fast, or exact-no-<lever>[-no-<lever>...] without the named "
            "levers of exact's compilecache+lowercache+parcompile+hoist_prev, fast-no-<lever>[-no-<lever>...] "
            "without the named levers of fast's "
            "compilecache+lowercache+parcompile+hoist_prev+nosub+nosub_fn+trimul+triatt+opm_fold+ln+proj+transition+txla)",
            str(cm.exception),
        )

    def test_fast_levers_step_aside_by_name_without_the_kernel(self):
        for name in ("layers_ln", "layers_transition"):  # Keep these kernels from initializing JAX.
            self.mp.setattr(f"colabdesign_opt.kernels.{name}.jax", None)
        import contextlib, io
        from colabdesign_opt import levers, report

        fake_hoist(self.mp)
        word = "fast-no-opm_fold"
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rep = colabdesign_opt.enable(word, strict=True)
        self.assertTrue(rep["active"], rep.get("reason"))
        self.assertEqual(rep["mode"], word)
        self.assertEqual(sorted(rep["levers"] + list(rep["skipped"])), sorted(modes_levers(word)))
        self.assertIn("trimul", rep["skipped"])
        self.assertTrue(rep["skipped"]["trimul"].startswith("cannot_run: "), rep["skipped"])
        for kl in levers.ATTENTION_KERNEL_LEVERS:
            self.assertNotIn(kl, rep["levers"])
        for l in levers.NEEDS_ATTENTION_KERNEL:
            self.assertTrue(rep["skipped"][l].startswith("no_attention_kernel: "), (l, rep["skipped"]))
        for l, why in rep["skipped"].items():
            self.assertRegex(
                err.getvalue(),
                rf"\[colabdesign-opt\] LEVER name={levers.registry.LEVERS[l].line_name.replace('.', '[.]')} state=skipped reason={why.split(':')[0]} ",
                l,
            )
        self.assertIn(f" skipped={','.join(rep['skipped'])} arm=kit ", report.active_line(rep))
        self.assertIn(f" levers={'+'.join(rep['levers'])} ", report.active_line(rep))
        self.assertRegex(err.getvalue(), r"\[colabdesign-opt\] LEVER name=opm_fold state=off reason=ablated ")
        self.assertEqual(colabdesign_opt.status()["levers_installed"], rep["levers"])
        stack.reset_for_tests()

    def test_a_missing_lever_at_activation_refuses_the_mode(self):
        from colabdesign_opt import levers, modes, report

        self.mp.setattr(
            levers,
            "install",
            lambda mode: {
                "mode": mode,
                "levers": [
                    "compilecache", "lowercache", "parcompile", "hoist_prev", "nosub", "nosub_fn", "trimul", "triatt",
                    "opm_fold", "ln", "proj", "transition", "txla",
                ],
                "levers_installed": ["compilecache", "lowercache", "parcompile", "hoist_prev", "nosub", "nosub_fn"],
                "pallas": None,
            },
        )
        rep = stack.activate("fast", route="api")
        self.assertFalse(rep["active"])
        self.assertEqual(
            rep["reason"],
            "mode fast: internal error: optimization(s) trimul,triatt,opm_fold,ln,proj,transition,txla were "
            "neither installed nor skipped "
            "(installed=compilecache,lowercache,parcompile,hoist_prev,nosub,nosub_fn skipped=none)",
        )
        self.assertEqual(report.active_line(rep), f"NOT ACTIVE reason={rep['reason']}")
        self.assertNotIn("levers_installed", rep)
        stack.reset_for_tests()
        with self.assertRaises(stack.ActivationError):
            stack.activate("fast", route="api", strict=True)
        self.assertFalse(hasattr(modes, "ENV_ALLOW_PARTIAL"))
        self.assertFalse(hasattr(stack, "PartialActivation"))

    def test_stack_drift_is_named_not_refused(self):
        from colabdesign_opt import report

        p = _stubs.pins()
        py = ".".join(map(str, sys.version_info[:3]))
        asserted = [n for n in (p.get("pins_asserted") or []) if n != "colabdesign"]
        self.assertTrue(asserted, p.get("pins_asserted"))
        name = asserted[0]
        fake = dict(p, pins=dict(p["pins"], **{name: "0.0.0.dev0"}), python=py)
        drift = stack.stack_drift(fake)
        self.assertIn(name, drift)
        self.assertTrue(drift[name].endswith("!=0.0.0.dev0"), drift)
        self.assertNotIn("python", drift)
        self.assertEqual(stack.stack_drift(dict(p, pins_asserted=["colabdesign"], python=py)), {})
        vi = sys.version_info
        patch = f"{vi[0]}.{vi[1]}.{vi[2] + 3}"
        self.assertEqual(
            stack.stack_drift(dict(p, pins_asserted=["colabdesign"], python=patch)), {"python": f"{py}!={patch}"}
        )
        self.assertEqual(stack.load_check_pins().python_pin({"python": patch})["status"], "not_pinned")
        self.mp.setattr(stack, "pins", lambda environ=None: fake)
        rep = stack.activate("fast", route="check", dry_run=True)
        self.assertTrue(rep["active"], rep.get("reason"))
        self.assertEqual(rep["stack_drift"], drift)
        self.assertIn(f" stack_drift={name}:{drift[name]}", report.active_line(rep) + " ")

    def test_late_activation_refused(self):
        fake_kernel(self.mp)
        fake_hoist(self.mp)
        import colabdesign

        m = colabdesign.mk_afdesign_model(protocol="binder", use_multimer=True)
        rep = colabdesign_opt.enable("fast")
        self.assertFalse(rep["active"])
        self.assertIn("1 mk_af_model instance(s) already exist", rep["reason"])
        del m
        import gc

        gc.collect()
        self.assertEqual(stack.model_instances(), 0)
        rep = colabdesign_opt.enable("fast")
        self.assertTrue(rep["active"], rep.get("reason"))

    def test_markers_from_another_caller_refused(self):
        from colabdesign_opt import nosub
        import colabdesign  # noqa: F401

        nosub.install()
        rep = colabdesign_opt.enable("fast")
        self.assertFalse(rep["active"])
        self.assertIn("other code in this process has already installed", rep["reason"])

    def test_off_applies_nothing(self):
        rep = colabdesign_opt.enable("off")
        self.assertTrue(rep["active"])
        self.assertEqual(rep["levers"], [])
        self.assertNotIn("levers_installed", rep)
        self.assertEqual(
            stack.kit_markers(),
            {
                "compilecache": False,
                "lowercache": False,
                "parcompile": False,
                "hoist_prev": False,
                "nosub": False,
                "nosub_fn": False,
                "trimul": False,
                "pallas": False,
                "triatt": False,
                "opm_fold": False,
                "ln": False,
                "proj": False,
                "transition": False,
                "txla": False,
            },
        )

    def test_unknown_name(self):
        rep = colabdesign_opt.enable("turbo")
        self.assertFalse(rep["active"])
        self.assertIn("turbo", rep["reason"])
        with self.assertRaises(colabdesign_opt.ActivationError):
            colabdesign_opt.enable("turbo", strict=True)

    def test_card_check(self):
        p = _stubs.pins()
        self.assertTrue(stack.card_check(p, _stubs.GPU)["ok"])
        self.assertNotIn("note", stack.card_check(p, _stubs.GPU))
        a100 = stack.card_check(p, {"name": "NVIDIA A100-SXM4-80GB", "memory_mib": 81920, "cc": "8.0"})
        self.assertEqual(
            (a100["ok"], a100["reason"], a100["note"]),
            (True, None, "card 'NVIDIA A100-SXM4-80GB' != 'NVIDIA H100 80GB HBM3' — not the tested card"),
        )
        self.assertIn(
            "memory", stack.card_check(p, {"name": _stubs.GPU["name"], "memory_mib": 40000, "cc": "9.0"})["note"]
        )
        v100 = stack.card_check(p, {"name": "Tesla V100-SXM2-32GB", "memory_mib": 32768, "cc": "7.0"})
        self.assertEqual(
            (v100["ok"], v100["reason"], v100["note"]),
            (
                True,
                None,
                (
                    "card 'Tesla V100-SXM2-32GB' != 'NVIDIA H100 80GB HBM3'; memory 32768 MiB outside 1% of 81559 "
                    "MiB; compute capability is 7.0, but the Pallas kernels need 8.0 or higher — not the tested card"
                ),
            ),
        )
        self.assertTrue(stack.card_check(p, {"name": "NVIDIA A100-SXM4-80GB", "memory_mib": 81920})["ok"])
        self.assertEqual(stack.card_check(p, {})["reason"], "no GPU visible")

    def test_a_card_below_the_kernel_floor_is_named_and_engaged(self):
        from colabdesign_opt import report

        self.gpu = {"name": "Tesla V100-SXM2-32GB", "memory_mib": 32768, "cc": "7.0"}
        for mode, levers in (
            (
                "fast",
                "compilecache+lowercache+parcompile+hoist_prev+nosub+nosub_fn+trimul+triatt+opm_fold+ln+proj+transition+txla",
            ),
            ("exact", "compilecache+lowercache+parcompile+hoist_prev"),
        ):
            rep = stack.activate(mode, route="check", dry_run=True)
            self.assertTrue(rep["active"], rep.get("reason"))
            self.assertIn(
                "compute capability is 7.0, but the Pallas kernels need 8.0 or higher — not the tested card",
                rep["card"]["note"],
            )
            self.assertIn(
                f" gpu=Tesla-V100-SXM2-32GB(sm70,32768MiB) levers={levers} skipped=none arm=kit ",
                report.active_line(rep),
            )
        self.assertTrue(stack.activate("off", route="check", dry_run=True)["active"])
        self.gpu = {"name": "NVIDIA A100-SXM4-80GB", "memory_mib": 81920, "cc": "8.0"}
        rep = stack.activate("fast", route="check", dry_run=True)
        self.assertTrue(rep["active"], rep.get("reason"))
        self.assertEqual(
            rep["card"]["note"], "card 'NVIDIA A100-SXM4-80GB' != 'NVIDIA H100 80GB HBM3' — not the tested card"
        )
        self.assertIn(
            " gpu=NVIDIA-A100-SXM4-80GB(sm80,81920MiB) "
            "levers=compilecache+lowercache+parcompile+hoist_prev+nosub+nosub_fn+trimul+triatt+opm_fold+ln+proj+transition+txla "
            "skipped=none arm=kit ",
            report.active_line(rep),
        )


WATCHED_ROOTS = ("colabdesign_opt", "opt_core", "colabdesign", "jax", "jaxlib", "haiku", "numpy", "af2_flash_pallas")
STARTUP_PROBE = (
    "import sys\nprint('LOADED', sorted(m for m in sys.modules if m.split('.')[0] in " + repr(WATCHED_ROOTS) + "))\n"
    "print('TRIG', [type(f).__name__ for f in sys.meta_path if type(f).__module__.startswith('colabdesign_opt')])\n"
    "print('HASHLIB', 'hashlib' in sys.modules)"
)
STARTUP_CHAIN = ["colabdesign_opt", "colabdesign_opt._autoload"]
STARTUP_CHAIN_MODE = ["colabdesign_opt", "colabdesign_opt._autoload", "colabdesign_opt.names"]


class TestAutoloadUnit(unittest.TestCase):
    def tearDown(self):
        sys.meta_path[:] = [f for f in sys.meta_path if not isinstance(f, _autoload.Finder)]

    def test_install(self):
        self.assertIsNone(_autoload.install({}))
        self.assertIsNone(_autoload.install({"COLABDESIGN_OPT": "off"}))
        f = _autoload.install({"COLABDESIGN_OPT": "turbo"})
        self.assertIsInstance(f, _autoload.Finder)
        self.assertIn("unknown COLABDESIGN_OPT='turbo'", f.refusal)
        sys.meta_path.remove(f)
        for name in ("exact", "fast"):
            f = _autoload.install({"COLABDESIGN_OPT": name})
            self.assertIsInstance(f, _autoload.Finder)
            self.assertIsNone(f.refusal)
            self.assertIs(_autoload.install({"COLABDESIGN_OPT": name}), f)
            self.assertIn(f, sys.meta_path)
            sys.meta_path.remove(f)

    def test_env_name_is_the_tables(self):
        from colabdesign_opt import modes

        # `_autoload` keeps its own copy to avoid imports, so check they match.
        self.assertEqual(_autoload.ENV, modes.ENV)

    def test_driver_process_refusal(self):
        for a0 in ("stock_design.py", "kit_launch.py", "/x/y/stock_launch.py"):
            self.assertIsNotNone(_autoload.driver_process_refusal([a0]), a0)
        self.assertIsNone(_autoload.driver_process_refusal(["/home/u/my_pipeline.py"]))
        self.assertIsNone(_autoload.driver_process_refusal(["-c"]))


@unittest.skipUnless(_stubs.tree_present(), "release tree not present around the package")
class TestAutoloadProcess(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="cd_opt_autoload_")
        cls.site = _stubs.make_stub_stack(cls.tmp)
        d = _stubs.nvidia_smi_stub(cls.tmp)
        cls.env = _stubs.child_env(cls.site, PATH=d + os.pathsep + os.environ["PATH"], COLABDESIGN_OPT_HOME=_stubs.TREE)

    def run_py(self, code, **env):
        return subprocess.run(
            [sys.executable, "-c", "import colabdesign_opt._autoload\n" + code],
            env=dict(self.env, **env),
            capture_output=True,
            text=True,
            cwd=self.tmp,
        )

    def test_env_route_activates_on_import(self):
        r = self.run_py(
            "import colabdesign, colabdesign_opt\n"
            "print('reached', colabdesign_opt.status()['active'], "
            "'+'.join(colabdesign_opt.status()['levers_installed']))",
            COLABDESIGN_OPT="exact",
        )
        self.assertEqual(r.returncode, 0, r.stderr[-1500:])
        self.assertRegex(
            r.stderr,
            r"\[colabdesign-opt\] LEVER name=hoist_prev state=skipped reason=cannot_run impl=hoist_prev@kit origin=kit detail=HoistPrevError:\S+ source=install pid=\d+",
        )
        self.assertIn("[colabdesign-opt] ACTIVE mode=exact route=env tier=1 class=exact ", r.stderr)
        self.assertIn(" levers=compilecache+lowercache+parcompile skipped=hoist_prev arm=kit ", r.stderr)
        self.assertIn("reached True compilecache+lowercache+parcompile", r.stdout)
        self.assertNotIn("NOT ACTIVE", r.stderr)
        r = self.run_py("import colabdesign, colabdesign_opt\nprint('unreachable')", COLABDESIGN_OPT="turbo")
        self.assertEqual(r.returncode, 3)
        self.assertIn(
            "[colabdesign-opt] NOT ACTIVE reason=unknown COLABDESIGN_OPT='turbo' (expected off|exact|fast, or "
            "<mode>-no-<lever>[-no-<lever>...])",
            r.stderr,
        )
        self.assertNotIn("unreachable", r.stdout)
        r = self.run_py(
            "import colabdesign, colabdesign_opt\n"
            "st = colabdesign_opt.status(); print('reached', st['active'], '+'.join(st['levers_installed']), "
            "','.join(st.get('skipped') or {}))",
            COLABDESIGN_OPT="fast",
        )
        self.assertEqual(r.returncode, 0, r.stderr[-2500:])
        self.assertIn("reached True ", r.stdout)
        self.assertIn("[colabdesign-opt] ACTIVE mode=fast route=env tier=2 class=precision ", r.stderr)
        self.assertNotIn("NOT ACTIVE", r.stderr)
        act = [l for l in r.stderr.splitlines() if l.startswith("[colabdesign-opt] ACTIVE ")][0]
        on, aside = (
            act.split(" levers=")[1].split(" ")[0].split("+"),
            act.split(" skipped=")[1].split(" ")[0].split(","),
        )
        self.assertIn("hoist_prev", aside)
        self.assertIn("trimul", aside)
        self.assertIn("nosub", on)
        for l in aside:
            self.assertRegex(
                r.stderr,
                rf"\[colabdesign-opt\] LEVER name=\S+ state=skipped reason=(cannot_run|no_attention_kernel) (\S+ )*source=install",
                l,
            )
        self.assertEqual(sorted(on + aside), sorted(modes_levers("fast")))
        r = self.run_py(
            "import colabdesign, colabdesign_opt, sys\n"
            "print('ST', colabdesign_opt.status()['active'], [type(f).__name__ for f in sys.meta_path if "
            "'colabdesign_opt' in type(f).__module__])"
        )
        self.assertEqual(r.returncode, 0)
        self.assertIn("ST False []", r.stdout)

    def test_startup_imports_nothing(self):
        """Check which modules the autoload hook imports at interpreter start."""
        for env, expect, finders in (
            ({}, STARTUP_CHAIN, []),
            ({"COLABDESIGN_OPT": "off"}, STARTUP_CHAIN, []),
            ({"COLABDESIGN_OPT": "fast"}, STARTUP_CHAIN_MODE, ["Finder"]),
            ({"COLABDESIGN_OPT": "turbo"}, STARTUP_CHAIN_MODE, ["Finder"]),
        ):
            r = subprocess.run(
                [sys.executable, "-c", "import colabdesign_opt._autoload\n" + STARTUP_PROBE],
                env=dict(self.env, **env),
                capture_output=True,
                text=True,
                cwd=self.tmp,
            )
            self.assertEqual(r.returncode, 0, r.stderr[-800:])
            self.assertEqual(r.stdout.splitlines()[0], f"LOADED {expect}", env)
            self.assertEqual(r.stdout.splitlines()[1], f"TRIG {finders}", env)
            # names.py imports hashlib only inside a function.
            self.assertEqual(r.stdout.splitlines()[2], "HASHLIB False", env)

    def test_env_route_refused_name_exits_3_at_the_trigger(self):
        r = self.run_py("print('before')\nimport colabdesign\nprint('unreachable')", COLABDESIGN_OPT="turbo")
        self.assertEqual(r.returncode, 3)
        self.assertIn("before", r.stdout)
        self.assertNotIn("unreachable", r.stdout)
        self.assertEqual(r.returncode, 3)
        self.assertIn("unknown COLABDESIGN_OPT='turbo'", r.stderr)
        r = self.run_py("import json\nprint('no trigger, no refusal')", COLABDESIGN_OPT="turbo")
        self.assertEqual(r.returncode, 0)
        self.assertNotIn("NOT ACTIVE", r.stderr)

    def test_env_route_core_missing_exits_3(self):
        hide = os.path.join(self.tmp, "hide")
        os.makedirs(os.path.join(hide, "opt_core"), exist_ok=True)
        open(os.path.join(hide, "opt_core", "__init__.py"), "w").write(
            "raise ImportError('opt_core hidden for the test')\n"
        )
        r = self.run_py(
            "import colabdesign\nprint('unreachable')",
            COLABDESIGN_OPT="fast",
            PYTHONPATH=hide + os.pathsep + self.env["PYTHONPATH"],
        )
        self.assertEqual(r.returncode, 3, r.stderr[-600:])
        self.assertNotIn("unreachable", r.stdout)
        self.assertIn("[colabdesign-opt] NOT ACTIVE: reason=core_mismatch: requires opt_core ", r.stderr)
        self.assertIn("found v? at ", r.stderr)
        self.assertNotIn("Traceback", r.stderr)

    def test_pth_route_core_missing_exits_3(self):
        """Check that `import colabdesign` exits 3 under the .pth hook in `fast` without opt_core."""
        sitedir = os.path.join(self.tmp, "sitedir")
        os.makedirs(sitedir, exist_ok=True)
        shutil.copy(os.path.join(_stubs.OPT_DIR, "colabdesign_opt_autoload.pth"), sitedir)
        hide = os.path.join(self.tmp, "hide2")
        os.makedirs(os.path.join(hide, "opt_core"), exist_ok=True)
        open(os.path.join(hide, "opt_core", "__init__.py"), "w").write(
            "raise ImportError('opt_core hidden for the test')\n"
        )
        code = f"import site; site.addsitedir({sitedir!r}); print('started'); import colabdesign; print('unreachable')"
        env = dict(self.env, COLABDESIGN_OPT="fast", PYTHONPATH=hide + os.pathsep + self.env["PYTHONPATH"])
        r = subprocess.run([sys.executable, "-S", "-c", code], env=env, capture_output=True, text=True, cwd=self.tmp)
        self.assertEqual(r.returncode, 3, r.stderr[-800:])
        self.assertIn("started", r.stdout)
        self.assertNotIn("unreachable", r.stdout)
        self.assertIn("[colabdesign-opt] NOT ACTIVE: reason=core_mismatch: requires opt_core ", r.stderr)
        self.assertNotIn("Traceback", r.stderr)
        self.assertNotIn("Error processing line", r.stderr)

    @unittest.skipIf(_stubs.host_nvidia_smi(), "a real nvidia-smi is on PATH: the no-GPU cases need a host without one")
    def test_env_route_without_a_gpu(self):
        r = self.run_py("import colabdesign\nprint('reached')", COLABDESIGN_OPT="fast", PATH=os.environ["PATH"])
        self.assertEqual(r.returncode, 0, r.stderr[-2500:])
        self.assertIn("reached", r.stdout)
        self.assertNotIn("NOT ACTIVE", r.stderr)
        self.assertIn("[colabdesign-opt] ACTIVE mode=fast route=env ", r.stderr)
        self.assertRegex(r.stderr, r"\[colabdesign-opt\] LEVER name=compilecache state=skipped reason=cannot_run ")
        act = [l for l in r.stderr.splitlines() if l.startswith("[colabdesign-opt] ACTIVE ")][0]
        self.assertIn("compilecache", act.split(" skipped=")[1].split(" ")[0].split(","))
        r = self.run_py("import colabdesign\nprint('reached')", COLABDESIGN_OPT="off", PATH=os.environ["PATH"])
        self.assertEqual(r.returncode, 0, r.stderr[-800:])
        self.assertIn("reached", r.stdout)
        self.assertNotIn("NOT ACTIVE", r.stderr)

    def test_env_route_refusals_exit_3(self):
        script = os.path.join(self.tmp, "stock_design.py")
        open(script, "w").write("import colabdesign_opt._autoload\nimport colabdesign\nprint('unreachable')\n")
        r = subprocess.run(
            [sys.executable, script],
            env=dict(self.env, COLABDESIGN_OPT="fast"),
            capture_output=True,
            text=True,
            cwd=self.tmp,
        )
        self.assertEqual(r.returncode, 3)
        self.assertIn("stock_design.py chooses its own mode", r.stderr)


GATE = "[colabdesign-opt] NOT ACTIVE: reason=core_missing:opt_core (requires opt_core >= v"


@unittest.skipUnless(_stubs.tree_present(), "release tree not present around the package")
class TestInstalledPthCoreAbsent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import venv
        from colabdesign_opt import __version__

        cls.tmp = tempfile.mkdtemp(prefix="cd_opt_pth_")
        cls.venv = os.path.join(cls.tmp, "venv")
        venv.EnvBuilder(with_pip=False, symlinks=True).create(cls.venv)
        cls.py = os.path.join(cls.venv, "bin", "python")
        sp = subprocess.run(
            [cls.py, "-c", "import site; print(site.getsitepackages()[0])"], capture_output=True, text=True, check=True
        ).stdout.strip()
        with open(os.path.join(sp, f"__editable__.colabdesign_opt-{__version__}.pth"), "w") as fh:
            fh.write(_stubs.OPT_DIR + "\n")
        with open(os.path.join(_stubs.OPT_DIR, "colabdesign_opt_autoload.pth")) as src, open(
            os.path.join(sp, "colabdesign_opt_autoload.pth"), "w"
        ) as dst:
            dst.write(src.read())
        cls.env = {k: v for k, v in os.environ.items() if not k.startswith(("COLABDESIGN_OPT", "AF_PALLAS_", "PYTHON"))}
        cls.env.update(
            PATH=os.path.join(cls.venv, "bin") + os.pathsep + os.environ.get("PATH", ""), COLABDESIGN_OPT="fast"
        )
        r = subprocess.run(
            [cls.py, "-c", "import importlib.util as u; print(u.find_spec('opt_core'))"],
            env=cls.env,
            capture_output=True,
            text=True,
        )
        assert r.stdout.strip() == "None", f"the test venv must see no opt_core: {r.stdout!r} {r.stderr!r}"

    def probe_line(self, path):
        lines = [l for l in open(path, encoding="utf-8").read().splitlines() if l.startswith('python -c "import sys')]
        self.assertEqual(len(lines), 1, path)
        return lines[0]

    def test_startup_imports_nothing_of_the_core_and_kills_nothing(self):
        r = subprocess.run(
            [self.py, "-c", "import sys, colabdesign_opt; print('ok', 'opt_core' in sys.modules)"],
            env=self.env,
            capture_output=True,
            text=True,
        )
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "ok False"), r.stderr)

    def test_interpreter_start_holds_the_hook_chain_only(self):
        base = {k: v for k, v in self.env.items() if k != "COLABDESIGN_OPT"}
        for env, expect, finders in (
            (base, STARTUP_CHAIN, []),
            (dict(base, COLABDESIGN_OPT="off"), STARTUP_CHAIN, []),
            (dict(base, COLABDESIGN_OPT="fast"), STARTUP_CHAIN_MODE, ["Finder"]),
        ):
            r = subprocess.run([self.py, "-c", STARTUP_PROBE], env=env, capture_output=True, text=True, cwd=self.tmp)
            self.assertEqual(r.returncode, 0, r.stderr[-600:])
            self.assertEqual(
                r.stdout.splitlines(),
                [f"LOADED {expect}", f"TRIG {finders}", "HASHLIB False"],
                env.get("COLABDESIGN_OPT"),
            )

    def test_config_and_runsh_probes_name_the_missing_core(self):
        for path in (os.path.join(_stubs.TREE, "configs", "h100.env"), os.path.join(_stubs.TREE, "run.sh")):
            probe = self.probe_line(path)
            r = subprocess.run(
                ["bash", "-c", probe],
                env=dict(self.env, MODEL_OPT=_stubs.TREE, HERE=_stubs.TREE),
                capture_output=True,
                text=True,
                cwd=self.tmp,
            )
            self.assertEqual(r.returncode, 3, (path, r.stderr))
            self.assertIn(GATE, r.stderr, path)
            self.assertEqual(r.stderr.count("NOT ACTIVE"), 1, r.stderr)
            self.assertNotIn("not importable", r.stderr)
            self.assertNotIn("package_missing", r.stderr)
            self.assertNotIn("Traceback", r.stderr)
        r = subprocess.run(
            ["bash", "-c", f"source {os.path.join(_stubs.TREE, 'configs', 'h100.env')}; echo after=$?"],
            env=self.env,
            capture_output=True,
            text=True,
            cwd=self.tmp,
        )
        self.assertIn(GATE, r.stderr)
        self.assertEqual(r.stderr.count("NOT ACTIVE"), 1, r.stderr)
        self.assertNotIn("after=0", r.stdout)
        r = subprocess.run(
            ["bash", os.path.join(_stubs.TREE, "run.sh"), "check", "--config", "h100", "--mode", "fast"],
            env=self.env,
            capture_output=True,
            text=True,
            cwd=self.tmp,
        )
        self.assertEqual(r.returncode, 3, r.stderr)
        self.assertIn(GATE, r.stderr)
        self.assertEqual(r.stderr.count("NOT ACTIVE"), 1, r.stderr)
        self.assertNotIn("Traceback", r.stderr)

    def test_env_route_trigger_names_the_missing_core(self):
        stub = os.path.join(self.tmp, "stub")
        os.makedirs(os.path.join(stub, "colabdesign"), exist_ok=True)
        open(os.path.join(stub, "colabdesign", "__init__.py"), "w").write("")
        r = subprocess.run(
            [self.py, "-c", "import colabdesign; print('unreachable')"],
            env=dict(self.env, PYTHONPATH=stub),
            capture_output=True,
            text=True,
            cwd=self.tmp,
        )
        self.assertEqual(r.returncode, 3, r.stderr)
        self.assertIn(GATE, r.stderr)
        self.assertNotIn("unreachable", r.stdout)
        self.assertNotIn("Traceback", r.stderr)


if __name__ == "__main__":
    unittest.main()
