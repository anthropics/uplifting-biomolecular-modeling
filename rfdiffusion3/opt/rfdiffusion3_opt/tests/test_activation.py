"""Tests for mode activation, run in subprocesses with fake rfd3 installs and a fake nvidia-smi."""

import json
import os
import tempfile
import unittest

from .. import modes, registry
from . import _fixtures as fx

ENABLE = '''
import json, os, sys
import rfdiffusion3_opt
mode = sys.argv[1]
strict = "--strict" in sys.argv
try:
    rep = rfdiffusion3_opt.enable(mode, strict=strict)
except rfdiffusion3_opt.ActivationError as e:
    print(json.dumps({"error": str(e), "env": os.environ.get("RFD3_HOIST")})); sys.exit(3)
print(json.dumps({"active": rep.get("active"), "reason": rep.get("reason"), "findings": rep.get("findings"), "env": os.environ.get("RFD3_HOIST"),
                  "interpreter": (rep.get("interpreter") or {}).get("label"), "gpu": rep.get("gpu"), "applied": rep.get("applied"),
                  "levers": {k: rep.get(k) for k in ("levers_planned", "levers_applied", "levers_fallback", "levers_unavailable", "partial")},
                  "env_present": rep.get("env_present"), "attn_pin": rep.get("attn_pin"),
                  "det_env": rep.get("det_env"), "pins": rep.get("pins"), "env_line": rep.get("env_line"),
                  "levers_in_environ": sorted(k for k in ("RFD3_HOIST", "RFD3_FZT", "RFD3_CUDAGRAPH", "RFD3_INIT_CHUNK", "RFD3_COMPILE", "RFD3_TOKEN_SDPA", "RFD3_GATHER_ATTN") if k in os.environ),
                  "hook": rfdiffusion3_opt.stack.applied_hook() is not None, "status_same": rfdiffusion3_opt.status() is rep}))
'''


class TestEnable(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.bin = fx.fake_gpu(os.path.join(self.td.name, "bin"))
        self.patched = fx.make_site(os.path.join(self.td.name, "p"), "patched")
        self.pristine = fx.make_site(os.path.join(self.td.name, "s"), "pristine")

    def tearDown(self):
        self.td.cleanup()

    def _enable(self, site, mode="exact", env=None, strict=False, bin_dir=None):
        r = fx.run_py(
            ENABLE,
            site,
            env=env,
            bin_dir=self.bin if bin_dir is None else bin_dir,
            argv=[mode] + (["--strict"] if strict else []),
        )
        try:
            data = json.loads(r.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            self.fail(f"no JSON from the child: rc={r.returncode}\n{r.stdout}\n{r.stderr}")
        return r, data

    def test_exact_activates_on_a_patched_interpreter(self):
        r, d = self._enable(self.patched)
        self.assertTrue(d["active"], d)
        self.assertEqual(d["env"], "1")
        self.assertEqual(d["interpreter"], "patched")
        self.assertEqual(d["gpu"]["name"], "NVIDIA H100 80GB HBM3")
        self.assertEqual(d["gpu"]["sm"], "90")
        self.assertEqual(d["applied"], "at-import")
        self.assertEqual(
            d["levers"],
            {
                "levers_planned": ["RFD3_CUDAGRAPH", "RFD3_FZT", "RFD3_HOIST", "RFD3_INIT_CHUNK"],
                "levers_applied": ["RFD3_CUDAGRAPH", "RFD3_FZT", "RFD3_HOIST", "RFD3_INIT_CHUNK"],
                "levers_fallback": [],
                "levers_unavailable": [],
                "partial": False,
            },
        )
        self.assertTrue(d["status_same"])
        self.assertTrue(d["hook"])
        self.assertEqual(d["pins"]["ok"], True)
        self.assertEqual(d["pins"]["notes"], [])
        self.assertNotIn("] PINS ", r.stderr)
        self.assertIn(
            "[rfdiffusion3-opt] ACTIVE mode=exact env=RFD3_HOIST=1,RFD3_FZT=1,RFD3_CUDAGRAPH=1,RFD3_INIT_CHUNK=1 "
            "interpreter=patched(10/10 patched)",
            r.stderr,
        )
        self.assertIn("gpu=NVIDIA H100 80GB HBM3(sm90)", r.stderr)
        self.assertIn("[rfdiffusion3-opt] EXIT pid=", r.stderr)
        self.assertIn("rfd3.model.hoist was never loaded in this process", r.stderr)

    def test_exact_refused_on_a_pristine_interpreter(self):
        r, d = self._enable(self.pristine)
        self.assertFalse(d["active"])
        self.assertIsNone(d["env"])
        self.assertIn("missing or out of date in this Python environment (rfd3 state: pristine", d["reason"])
        self.assertIn("install rebind", d["reason"])
        self.assertIn("[rfdiffusion3-opt] NOT ACTIVE: the kit's patches are missing", r.stderr)
        self.assertEqual(
            d["levers"],
            {
                "levers_planned": ["RFD3_CUDAGRAPH", "RFD3_FZT", "RFD3_HOIST", "RFD3_INIT_CHUNK"],
                "levers_applied": [],
                "levers_fallback": [],
                "levers_unavailable": [],
                "partial": False,
            },
        )
        r, d = self._enable(self.pristine, strict=True)
        self.assertEqual(r.returncode, 3)
        self.assertIn("error", d)

    def test_exact_and_fast_proceed_on_any_gpu_class_without_a_note(self):
        a100 = fx.fake_gpu(os.path.join(self.td.name, "bin80"), line="NVIDIA A100-SXM4-80GB, 8.0, 81920 MiB, 580.95.05")
        for mode, env_line in (
            ("exact", "RFD3_HOIST=1,RFD3_FZT=1,RFD3_CUDAGRAPH=1,RFD3_INIT_CHUNK=1"),
            (
                "fast",
                "RFD3_HOIST=1,RFD3_FZT=1,RFD3_CUDAGRAPH=1,RFD3_INIT_CHUNK=1,RFD3_COMPILE=1,RFD3_TOKEN_SDPA=1,RFD3_GATHER_ATTN=1",
            ),
        ):
            r, d = self._enable(self.patched, mode, bin_dir=a100)
            self.assertTrue(d["active"], d)
            self.assertEqual(d["env"], "1")
            self.assertEqual(d["applied"], "at-import")
            self.assertEqual(d["gpu"]["sm"], "80")
            self.assertIn(
                f"[rfdiffusion3-opt] ACTIVE mode={mode} env={env_line} interpreter=patched(10/10 patched)", r.stderr
            )
            self.assertIn("gpu=NVIDIA A100-SXM4-80GB(sm80)", r.stderr)
            self.assertNotIn("NOTE", r.stderr)
            self.assertNotIn("NOT ACTIVE", r.stderr)
            self.assertNotIn("sm_90", r.stderr)
            r, d = self._enable(self.patched, mode, bin_dir=a100, strict=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertNotIn("error", d)
        r, d = self._enable(self.patched, "off", bin_dir=a100)
        self.assertNotIn("NOTE", r.stderr)

    def test_exact_refused_without_gpu(self):
        """Check that `exact` is rejected when no nvidia-smi is on PATH."""
        nobin = os.path.join(self.td.name, "nobin")
        os.makedirs(nobin)
        r, d = self._enable(
            self.patched, bin_dir=nobin, env={"PATH": nobin + os.pathsep + os.path.dirname(fx.sys.executable)}
        )
        self.assertFalse(d["active"])
        self.assertIn("no NVIDIA GPU found", d["reason"])
        self.assertIsNone(d["gpu"])

    def test_off_exports_nothing(self):
        r, d = self._enable(self.pristine, "off")
        self.assertFalse(d["active"])
        self.assertIsNone(d["env"])
        self.assertIn("the mode is off", d["reason"])
        self.assertIn("[rfdiffusion3-opt] NOT ACTIVE mode=off env=none interpreter=pristine(", r.stderr)
        self.assertIn("(original code, no optimizations)", r.stderr)
        self.assertEqual(d["env_present"], [])
        self.assertEqual(
            d["levers"],
            {
                "levers_planned": [],
                "levers_applied": [],
                "levers_fallback": [],
                "levers_unavailable": [],
                "partial": False,
            },
        )
        r, d = self._enable(self.pristine, "off", env={"RFD3_HOIST": "1", "RFD3_LOW_MEMORY_MODE": "1"})
        self.assertFalse(d["active"])
        self.assertEqual(d["env_present"], ["RFD3_HOIST", "RFD3_LOW_MEMORY_MODE"])
        self.assertIn("env_present=RFD3_HOIST,RFD3_LOW_MEMORY_MODE", r.stderr)

    def test_the_pin_word_prints_on_the_active_line(self):
        r, d = self._enable(self.patched, "fast")
        self.assertTrue(d["active"], (d, r.stderr))
        self.assertIn(
            "ACTIVE mode=fast "
            "env=RFD3_HOIST=1,RFD3_FZT=1,RFD3_CUDAGRAPH=1,RFD3_INIT_CHUNK=1,RFD3_COMPILE=1,RFD3_TOKEN_SDPA=1,RFD3_GATHER_ATTN=1 "
            "interpreter=patched(10/10 patched) ",
            r.stderr,
        )
        self.assertRegex(r.stderr, r" applied=at-import attn_pin=1 alloc_conf=\S+")
        self.assertTrue(d["attn_pin"])
        r, d = self._enable(self.patched, "exact")
        self.assertIn(" applied=at-import attn_pin=1 alloc_conf=", r.stderr)
        self.assertTrue(d["attn_pin"])

    def test_environment_disagreement_is_refused(self):
        for env, needle in (
            ({"RFD3_HOIST": "0"}, "but exact mode needs"),
            ({"RFD3_COMPILE": "1"}, "exact mode doesn't support that variable"),
            ({"RFD3_GATHER_ATTN": "1"}, "RFD3_GATHER_ATTN is set to '1', but exact mode doesn't support that variable"),
            ({"RFD3_DENSE_SDPA_ATTENTION": "0"}, "forces sparse attention"),
            ({"RFD3_LOW_MEMORY_MODE": "1"}, "forces sparse attention"),
        ):
            r, d = self._enable(self.patched, env=env)
            self.assertFalse(d["active"], (env, d))
            self.assertIn(needle, d["reason"], env)
            self.assertEqual(
                d["levers_in_environ"],
                sorted(k for k in env if k in ("RFD3_HOIST", "RFD3_COMPILE", "RFD3_GATHER_ATTN")),
                env,
            )
        r, d = self._enable(self.patched, env={"RFD3_HOIST": "1"})
        self.assertTrue(d["active"])

    def test_the_deterministic_recipe_is_tolerated_and_reported(self):
        det = {"FOUNDRY_DET_SCATTER": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
        for mode in ("exact", "fast"):
            r, d = self._enable(self.patched, mode, env=det)
            self.assertTrue(d["active"], (mode, d))
            self.assertEqual(d["env"], "1")
            self.assertEqual(d["findings"], [])
            self.assertEqual(d["det_env"], det)
            self.assertIn(f"[rfdiffusion3-opt] ACTIVE mode={mode} env=RFD3_HOIST=1,", r.stderr)
            self.assertNotIn("NOT ACTIVE", r.stderr)
            r, d = self._enable(self.patched, mode, env=det, strict=True)
            self.assertEqual(r.returncode, 0, r.stderr)
        r, d = self._enable(self.patched, "exact", env={"FOUNDRY_DET_SCATTER": "1"})
        self.assertEqual(d["det_env"], {"FOUNDRY_DET_SCATTER": "1"})
        r, d = self._enable(self.patched, "exact")
        self.assertEqual(d["det_env"], {})

    def test_pins_are_reported_never_gated(self):
        """Check that a pin mismatch in the upstream install is reported, not rejected."""
        site = fx.unpin_distribution(fx.make_site(os.path.join(self.td.name, "unpinned"), "patched"))
        for mode in ("exact", "fast"):
            r, d = self._enable(site, mode)
            self.assertTrue(d["active"], (mode, d, r.stderr))
            self.assertEqual((d["env"], d["findings"], d["applied"]), ("1", [], "at-import"))
            self.assertFalse(d["pins"]["ok"])
            self.assertEqual(len(d["pins"]["notes"]), 1, d["pins"])
            self.assertIn(
                "rc-foundry 0.2.1.dev13+g4010e3e2e was installed from an unrecognized source. Expected version "
                "0.2.1.dev13+g4010e3e2e from",
                d["pins"]["notes"][0],
            )
            pins = [l for l in r.stderr.splitlines() if l.startswith("[rfdiffusion3-opt] PINS ")]
            self.assertEqual(pins, [f"[rfdiffusion3-opt] PINS {d['pins']['notes'][0]}"])
            self.assertLess(r.stderr.index("] PINS "), r.stderr.index("] ACTIVE mode="))
            self.assertNotIn("NOT ACTIVE", r.stderr)
            self.assertNotIn("pins:", d.get("reason") or "")
            r, d = self._enable(site, mode, strict=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertNotIn("error", d)
        r, d = self._enable(site, "off")
        self.assertEqual(
            len([l for l in r.stderr.splitlines() if l.startswith("[rfdiffusion3-opt] PINS ")]), 1, r.stderr
        )
        self.assertFalse(d["pins"]["ok"])
        r, d = self._enable(self.patched, "exact")
        self.assertEqual((d["pins"]["ok"], d["pins"]["notes"]), (True, []))
        self.assertNotIn("] PINS ", r.stderr)

    def test_an_unserved_line_leaves_the_optimizations_off(self):
        code = ENABLE.replace(
            "rfdiffusion3_opt.enable(mode, strict=strict)",
            "rfdiffusion3_opt.stack.activate(mode, strict=strict, trigger='design', argv=[t for t in "
            "sys.argv[2:] if t != '--strict'])",
        )
        base = ["out_dir=/o", "inputs=/s.json", "ckpt_path=/w.ckpt", "diffusion_batch_size=8"]
        for tok, feature, asked in (
            (
                "inference_sampler.use_classifier_free_guidance=true",
                "classifier-free guidance",
                "inference_sampler.use_classifier_free_guidance=true",
            ),
            ("inference_sampler.kind=symmetry", "symmetry sampler", "inference_sampler.kind=symmetry"),
        ):
            line = base + [tok]
            for mode in ("exact", "fast"):
                why = modes.unserved_reason(mode, feature, asked).removesuffix(f" {modes.STOCK_PATH}")
                r = fx.run_py(code, self.patched, bin_dir=self.bin, argv=[mode, "--strict"] + line)
                self.assertEqual(r.returncode, 0, r.stderr)
                d = json.loads(r.stdout.strip().splitlines()[-1])
                self.assertFalse(d["active"])
                self.assertEqual(d["applied"], "none")
                self.assertEqual((d["findings"], d["reason"]), ([], why))
                self.assertEqual((d["env"], d["levers_in_environ"], d["hook"]), (None, [], False))
                self.assertEqual(r.stderr.count(f"WARNING: {why} Running RFdiffusion3 without"), 1)
                self.assertNotIn("] ACTIVE ", r.stderr)
            r = fx.run_py(code, self.pristine, bin_dir=self.bin, argv=["off"] + line)
            d = json.loads(r.stdout.strip().splitlines()[-1])
            self.assertFalse(d["active"])
            self.assertEqual(d["findings"], [])
            self.assertIn("NOT ACTIVE mode=off", r.stderr)
        for extra in (
            [],
            ["inference_sampler.cfg_scale=2.0", "inference_sampler.cfg_t_max=0.5"],
            ["inference_sampler.use_classifier_free_guidance=false", "low_memory_mode=false"],
            [
                "inference_sampler.allow_realignment=true",
                "inference_sampler.s_jitter_origin=0.5",
                "inference_sampler.fraction_of_steps_to_fix_motif=0.3",
            ],
        ):
            r = fx.run_py(code, self.patched, bin_dir=self.bin, argv=["exact"] + base + extra)
            d = json.loads(r.stdout.strip().splitlines()[-1])
            self.assertTrue(d["active"], (extra, d))
            self.assertEqual(d["levers_in_environ"], ["RFD3_CUDAGRAPH", "RFD3_FZT", "RFD3_HOIST", "RFD3_INIT_CHUNK"])
            self.assertIn("] ACTIVE mode=exact ", r.stderr)
            self.assertNotIn("NOT ACTIVE", r.stderr)

    def test_unknown_modes(self):
        for word in ("other", "turbo"):
            r, d = self._enable(self.patched, word)
            self.assertFalse(d["active"])
            self.assertIn(f"'{word}' is not a mode (exact|fast|off)", d["reason"])

    def test_fast_exports_both_switches(self):
        r, d = self._enable(self.patched, "fast")
        self.assertTrue(d["active"], d.get("reason"))
        self.assertEqual(d["env"], "1")
        self.assertEqual(
            sorted(d["levers"]["levers_planned"]),
            [
                "RFD3_COMPILE",
                "RFD3_CUDAGRAPH",
                "RFD3_FZT",
                "RFD3_GATHER_ATTN",
                "RFD3_HOIST",
                "RFD3_INIT_CHUNK",
                "RFD3_TOKEN_SDPA",
            ],
        )
        self.assertEqual(
            d["levers_in_environ"],
            [
                "RFD3_COMPILE",
                "RFD3_CUDAGRAPH",
                "RFD3_FZT",
                "RFD3_GATHER_ATTN",
                "RFD3_HOIST",
                "RFD3_INIT_CHUNK",
                "RFD3_TOKEN_SDPA",
            ],
        )
        self.assertIn(
            "ACTIVE mode=fast "
            "env=RFD3_HOIST=1,RFD3_FZT=1,RFD3_CUDAGRAPH=1,RFD3_INIT_CHUNK=1,RFD3_COMPILE=1,RFD3_TOKEN_SDPA=1,RFD3_GATHER_ATTN=1 "
            "interpreter=patched(10/10 patched)",
            r.stderr,
        )
        r, d = self._enable(self.patched, "")
        self.assertEqual(modes.DEFAULT_MODE, "fast")
        self.assertTrue(d["active"], d)
        self.assertIn("ACTIVE mode=fast env=", r.stderr)
        r, d = self._enable(self.patched, "exact", env={"RFD3_COMPILE": "1"})
        self.assertFalse(d["active"])

    def test_second_mode_and_idempotence(self):
        code = (
            ENABLE
            + '''
rep2 = rfdiffusion3_opt.enable("exact")
rep3 = rfdiffusion3_opt.enable("off")
print(json.dumps({"same": rep2 is rep, "second": rep3.get("reason")}))
'''
        )
        r = fx.run_py(code, self.patched, bin_dir=self.bin, argv=["exact"])
        last = json.loads(r.stdout.strip().splitlines()[-1])
        self.assertTrue(last["same"])
        self.assertIn("Restart Python to use another mode", last["second"])

    def test_late_activation_is_refused(self):
        code = '''
import json, os, sys, types
m = types.ModuleType("rfd3.model.hoist"); m.HOIST = False
sys.modules["rfd3.model.hoist"] = m                       # the kit's module already imported: RFD3_HOIST was read at its import
import rfdiffusion3_opt
rep = rfdiffusion3_opt.enable("exact")
print(json.dumps({"active": rep["active"], "reason": rep.get("reason"), "env": os.environ.get("RFD3_HOIST")}))
'''
        r = fx.run_py(code, self.patched, bin_dir=self.bin)
        d = json.loads(r.stdout.strip().splitlines()[-1])
        self.assertFalse(d["active"])
        self.assertIn("was imported before exact mode was enabled", d["reason"])
        self.assertIsNone(d["env"])

    def test_kit_bytes_gate(self):
        """Check that activation fails and names the file when a kit file is missing."""
        with tempfile.TemporaryDirectory() as td:
            import shutil

            tree2 = os.path.join(td, "tree")
            shutil.copytree(
                registry.tree_home(), tree2, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache")
            )
            os.remove(os.path.join(tree2, registry.KIT_RELPATH, "patched", "rfd3", "model", "hoist.py"))
            r = fx.run_py(ENABLE, self.patched, env={"MODEL_OPT": tree2}, bin_dir=self.bin, argv=["exact"])
            d = json.loads(r.stdout.strip().splitlines()[-1])
            self.assertFalse(d["active"])
            self.assertIn("the kit's files have changed", d["reason"])
            self.assertIn("patched/rfd3/model/hoist.py", d["reason"])


class TestAutoload(unittest.TestCase):
    """Tests for activation through the .pth file and RFDIFFUSION3_OPT."""

    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.bin = fx.fake_gpu(os.path.join(self.td.name, "bin"))
        self.patched = fx.make_site(os.path.join(self.td.name, "p"), "patched")
        self.pristine = fx.make_site(os.path.join(self.td.name, "s"), "pristine")
        self.seen = os.path.join(self.td.name, "seen.json")

    def tearDown(self):
        self.td.cleanup()

    def _run(self, site, env, tail=""):
        code = (
            "import os, sys, json, rfdiffusion3_opt._autoload as a\nimport rfd3\n"
            + tail
            + "print(json.dumps({'finder': a.FINDER is not None, 'armed': getattr(a.FINDER, 'armed', None), "
            "'seen': rfd3.SEEN, 'after': os.environ.get('RFD3_HOIST'), 'hoist': "
            "getattr(sys.modules.get('rfd3.model.hoist'), 'HOIST', None)}))"
        )
        return fx.run_py(code, site, env=dict(env, RFD3_FAKE_SEEN=self.seen), bin_dir=self.bin)

    def test_fires_at_the_trigger_before_the_kit_module(self):
        """Check that environment variables are set before `rfd3.model.hoist` reads them at import."""
        fx.fake_torch(self.patched)
        r = self._run(self.patched, {"RFDIFFUSION3_OPT": "exact"}, tail="import rfd3.model.hoist\n")
        self.assertEqual(r.returncode, 0, r.stderr)
        d = json.loads(r.stdout.strip().splitlines()[-1])
        self.assertEqual((d["finder"], d["armed"]), (True, False))
        self.assertIsNone(d["seen"]["RFD3_HOIST"])
        self.assertEqual((d["after"], d["hoist"]), ("1", True))
        self.assertIn("ACTIVE mode=exact env=RFD3_HOIST=1", r.stderr)
        self.assertIn("trigger=rfd3", r.stderr)
        self.assertIn("[rfdiffusion3-opt] APPLIED rfd3.model.hoist RFD3_HOIST=True", r.stderr)

    def test_any_gpu_class_proceeds_without_a_note(self):
        fx.fake_torch(self.patched)
        sm90_bin, self.bin = (
            self.bin,
            fx.fake_gpu(os.path.join(self.td.name, "bin80"), line="NVIDIA A100-SXM4-80GB, 8.0, 81920 MiB, 580.95.05"),
        )
        try:
            for mode in ("exact", "fast"):
                if os.path.exists(self.seen):
                    os.remove(self.seen)
                r = self._run(self.patched, {"RFDIFFUSION3_OPT": mode}, tail="import rfd3.model.hoist\n")
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertIn(f"ACTIVE mode={mode} env=RFD3_HOIST=1,RFD3_FZT=1,RFD3_CUDAGRAPH=1", r.stderr)
                self.assertIn("gpu=NVIDIA A100-SXM4-80GB(sm80)", r.stderr)
                self.assertNotIn("NOTE", r.stderr)
                self.assertNotIn("NOT ACTIVE", r.stderr)
                d = json.loads(r.stdout.strip().splitlines()[-1])
                self.assertEqual((d["after"], d["hoist"]), ("1", True))
        finally:
            self.bin = sm90_bin
        r = self._run(self.patched, {"RFDIFFUSION3_OPT": "exact"}, tail="import rfd3.model.hoist\n")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("ACTIVE mode=exact env=RFD3_HOIST=1", r.stderr)
        self.assertNotIn("NOTE", r.stderr)

    def test_a_cfg_line_at_the_trigger_leaves_the_optimizations_off(self):
        fx.fake_torch(self.patched)
        code = (
            "import os, sys, json, rfdiffusion3_opt._autoload as a\n"
            "sys.argv = ['rfd3', 'design', 'out_dir=/o', 'inputs=/s.json'] + sys.argv[1:]\n"
            "import rfd3\n"
            "import rfd3.model.hoist\n"
            "print(json.dumps({'seen': rfd3.SEEN, 'after': os.environ.get('RFD3_HOIST'), 'hoist': "
            "getattr(sys.modules.get('rfd3.model.hoist'), 'HOIST', None)}))"
        )
        r = fx.run_py(
            code,
            self.patched,
            env={"RFDIFFUSION3_OPT": "exact", "RFD3_FAKE_SEEN": self.seen},
            bin_dir=self.bin,
            argv=["inference_sampler.use_classifier_free_guidance=true", "inference_sampler.cfg_scale=1.5"],
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertFalse(json.loads(r.stdout)["hoist"])
        for absent in ("] ACTIVE ", "] APPLIED "):
            self.assertNotIn(absent, r.stderr)
        r = fx.run_py(
            code,
            self.patched,
            env={"RFDIFFUSION3_OPT": "exact", "RFD3_FAKE_SEEN": self.seen},
            bin_dir=self.bin,
            argv=["inference_sampler.cfg_scale=1.5"],
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        d = json.loads(r.stdout.strip().splitlines()[-1])
        self.assertEqual((d["after"], d["hoist"]), ("1", True))
        self.assertIn("] ACTIVE mode=exact ", r.stderr)
        self.assertIn("trigger=rfd3", r.stderr)
        self.assertNotIn("NOT ACTIVE", r.stderr)

    def test_refusal_stops_the_process(self):
        r = self._run(self.pristine, {"RFDIFFUSION3_OPT": "exact"})
        self.assertEqual(r.returncode, 3)
        self.assertIn("NOT ACTIVE: the kit's patches are missing", r.stderr)
        self.assertEqual(r.stdout.strip(), "")

    def test_inert_without_the_switch(self):
        for env in ({}, {"RFDIFFUSION3_OPT": "off"}):
            r = self._run(self.pristine, env)
            self.assertEqual(r.returncode, 0, r.stderr)
            d = json.loads(r.stdout.strip().splitlines()[-1])
            self.assertFalse(d["finder"])
            self.assertIsNone(d["seen"]["RFD3_HOIST"])
            self.assertNotIn("[rfdiffusion3-opt]", r.stderr)

    def test_unknown_values_are_refused(self):
        for site in (self.patched, self.pristine):
            for word in ("turbo", "other"):
                if os.path.exists(self.seen):
                    os.remove(self.seen)
                r = self._run(site, {"RFDIFFUSION3_OPT": word})
                self.assertEqual(r.returncode, 3, r.stderr)
                self.assertEqual(
                    r.stderr.strip(), f"[rfdiffusion3-opt] NOT ACTIVE: '{word}' is not a mode (exact|fast|off)"
                )
                self.assertEqual(r.stdout.strip(), "")
                self.assertFalse(os.path.exists(self.seen))

    def test_applied_line_from_the_kit_module(self):
        with tempfile.TemporaryDirectory() as td:
            site = fx.make_site(td, "patched")
            with open(os.path.join(site, "rfd3", "model", "hoist.py"), "w") as fh:
                fh.write(
                    'import os\n'
                    'HOIST = os.environ.get("RFD3_HOIST", "0") == "1"\n'
                    'PARTS = {"pll", "dedup"}\n'
                    'HOIST_STATS = {"rollouts": 0}\n'
                    'COMPILE = False\n'
                    'TOKEN_SDPA = False\n'
                    'def describe():\n'
                    '    return {"RFD3_HOIST": HOIST, "parts": ",".join(sorted(PARTS)), "RFD3_COMPILE": COMPILE, '
                    '"RFD3_TOKEN_SDPA": TOKEN_SDPA}\n'
                )
            code = '''
import sys, json
from rfdiffusion3_opt import stack
f = stack.AppliedHook.install()
import rfd3.model.hoist as h
print(json.dumps({"applied": f.applied, "HOIST": h.HOIST, "in_meta_path": f in sys.meta_path}))
'''
            r = fx.run_py(code, site, env={"RFD3_HOIST": "1"}, bin_dir=self.bin)
            d = json.loads(r.stdout.strip().splitlines()[-1])
            self.assertTrue(d["applied"])
            self.assertTrue(d["HOIST"])
            self.assertFalse(d["in_meta_path"])
            self.assertIn(
                "[rfdiffusion3-opt] APPLIED rfd3.model.hoist RFD3_HOIST=True parts=dedup,pll "
                "RFD3_COMPILE=False RFD3_TOKEN_SDPA=False",
                r.stderr,
            )


if __name__ == "__main__":
    unittest.main()
