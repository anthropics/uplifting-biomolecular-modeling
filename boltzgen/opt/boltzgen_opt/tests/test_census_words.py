"""Tests for the `Boltz.predict_step` observer and the KERNELS and ACTIVE log lines."""

import json
import re
import shutil
import tempfile
import unittest

from boltzgen_opt import census, design, modes, report, stack
from boltzgen_opt.tests import _stubs

HOME = stack.opt_home()
TAIL_RE = re.compile(
    r" thresholds=\S+ compile=(?P<compile>\S+) torch=(?P<torch>\S+) cuda=(?P<cuda>\S+) py=(?P<py>\S+) tf32=(?P<tf32>\S+) "
    r"cudnn_tf32=(?P<cudnn_tf32>\S+) alloc_conf=(?P<alloc_conf>\S+) seed=(?P<seed>\S+)$"
)


class TestCallObserver(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="bgopt_observer_")
        cls.site = _stubs.materialize(cls.tmp)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    # Stub checkpoint state matches how boltz.py sets it up (l.446-455).
    CODE = (
        "import json, sys, torch\n"
        "calls = []\n"
        "torch.cuda.is_available = lambda: True\n"
        "torch.cuda.synchronize = lambda *a, **k: calls.append(1)\n"
        "from boltzgen_opt import census\n"
        "if IMPORT_FIRST: import boltzgen.model.models.boltz\n"
        "census.arm(sys.argv[1])\n"
        "hooked = any(type(f).__name__ == '_Hook' and f.name == census.UPSTREAM_MODEL_MODULE for f in "
        "sys.meta_path)\n"
        "import boltzgen.model.models.boltz as bz\n"
        "w = bz.Boltz.predict_step\n"
        "out = dict(hooked_before_import=hooked, marker=getattr(w, '_boltzgen_opt_census', None), "
        "again=census.install_call_observer(),\n"
        "           still_same=bz.Boltz.predict_step is w, "
        "wraps_stub=w.__wrapped__.__code__.co_filename.endswith('boltz.py'),\n"
        "           hook_left=any(type(f).__name__ == '_Hook' and f.name == census.UPSTREAM_MODEL_MODULE for f in "
        "sys.meta_path))\n"
        "m = bz.Boltz(); m.predict_args = dict(diffusion_samples=16); m.current_checkpoint_index = -1; "
        "m.checkpoint_paths = ['adherence.ckpt']\n"
        "torch.set_float32_matmul_precision('high')\n"
        "b1, b2, b4 = dict(id=1), dict(id=2, switch=True), dict(id=4, switch=True)\n"
        "r1 = m.predict_step(b1, 0); r2 = m.predict_step(b2, 1)\n"
        "try:\n"
        "    m.predict_step(dict(id=3, **{'raise': 'boom'}), 2)\n"
        "except RuntimeError as e:\n"
        "    out['raised'] = str(e)\n"
        "r4 = m.predict_step(batch=b4, batch_idx=3)\n"
        "torch.set_float32_matmul_precision('highest')\n"
        "out.update(identity=[r1 is b1, r2 is b2, r4 is b4], syncs=len(calls), loaded=m.loaded, "
        "index=m.current_checkpoint_index)\n"
        "print(json.dumps(out))\n"
    )

    def run_child(self, import_first=False, **env):
        pl = census.payload("off", "on", step="design", item="pdl1 ref", seed=42)
        rc, so, se = _stubs.run_py(
            self.CODE.replace("IMPORT_FIRST", str(bool(import_first))), _stubs.clean_env(self.site, **env), args=[pl]
        )
        self.assertEqual(rc, 0, se)
        self.assertFalse(
            [
                ln
                for ln in se.splitlines()
                if ln.startswith("[boltzgen-opt") and " KERNELS " not in ln and " PEAK " not in ln
            ],
            se,
        )
        return json.loads(so.strip().splitlines()[-1]), se

    def test_arm_then_import_wraps_once_and_passes_every_call_through(self):
        out, se = self.run_child()
        self.assertEqual(out["hooked_before_import"], True)
        self.assertEqual(out["marker"], "observer")
        self.assertEqual(
            (out["again"], out["still_same"], out["wraps_stub"], out["hook_left"]), (True, True, True, False)
        )
        self.assertEqual(out["identity"], [True, True, True])
        self.assertEqual(out["raised"], "boom")
        self.assertEqual(out["syncs"], 0)
        self.assertEqual((out["loaded"], out["index"]), (["adherence.ckpt"], 1))
        (rec,) = census.parse_lines(se.splitlines())
        m = TAIL_RE.search(rec["raw"])
        self.assertIsNotNone(m, rec["raw"])
        self.assertEqual(m["compile"], "off")
        self.assertEqual(m["seed"], "42")
        self.assertEqual(m["tf32"], "1/high")  # TF32 setting during the calls, not the one restored at exit.
        self.assertEqual(m["alloc_conf"], "unset")
        self.assertRegex(m["py"], r"^\d+\.\d+\.\d+$")
        self.assertNotIn("unknown", m["torch"] + m["cuda"] + m["cudnn_tf32"])

    def test_module_imported_before_the_arm_is_wrapped_at_the_arm(self):
        out, se = self.run_child(import_first=True, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        self.assertEqual(out["hooked_before_import"], False)
        self.assertEqual(
            (out["marker"], out["again"], out["still_same"], out["hook_left"], out["syncs"]),
            ("observer", True, True, False, 0),
        )
        (rec,) = census.parse_lines(se.splitlines())
        self.assertEqual(TAIL_RE.search(rec["raw"])["alloc_conf"], "expandable_segments:True")


class TestPayload(unittest.TestCase):
    def test_payload_carries_the_seed(self):
        p = census.parse_payload(census.payload("off", "on", step="design", item="a b", seed=3))
        self.assertEqual((p["item"], p["seed"]), ("a_b", "3"))
        self.assertNotIn("seed=", census.payload("off", "on"))
        self.assertEqual(
            census.parse_payload(census.payload("off", "on", step="design", item="a b", seed=3))["route"], "default"
        )
        res = modes.resolve("exact", HOME)
        env, _ = design.kit_env(res, "/r/job7", {"PATH": "/bin"}, seed=11)
        self.assertEqual(census.parse_payload(env[census.ENV_KERNELS])["seed"], "11")
        env, _ = design.kit_env(res, "/r/job7", {"PATH": "/bin"})
        self.assertNotIn("seed", census.parse_payload(env[census.ENV_KERNELS]))


class TestStackWords(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="bgopt_words_")
        cls.site = _stubs.materialize(cls.tmp)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def words(self, code, **env):
        rc, so, se = _stubs.run_py(
            code, _stubs.clean_env(self.site, **env), args=[census.payload("off", "on", step="design", seed=5)]
        )
        self.assertEqual(rc, 0, se)
        return json.loads(so.strip().splitlines()[-1])

    def test_compile_word(self):
        out = self.words(
            "import json, sys, torch, torch._dynamo.utils as u; from boltzgen_opt import census\n"
            "a = census.compile_word(); u.counters['stats']['unique_graphs'] += 2; b = census.compile_word()\n"
            "print(json.dumps([a, b]))\n"
        )
        self.assertEqual(out, ["off", "engaged[graphs=2]"])
        out = self.words(
            "import json; from boltzgen_opt import census; print(json.dumps([census.compile_word(), "
            "census.stack_words(census.parse_payload(__import__('sys').argv[1]))]))\n"
        )
        self.assertEqual(out[0], "unknown:torch-not-imported")
        self.assertIn("torch=unknown:torch-not-imported ", out[1])
        self.assertTrue(out[1].endswith(" alloc_conf=unset seed=5"), out[1])

    def test_words_read_torch_and_the_line_ends_with_them_in_order(self):
        out = self.words(
            "import json, sys, platform, torch; from boltzgen_opt import census; census.arm(sys.argv[1], "
            "print_if_unused=False)\n"
            "torch.backends.cudnn.allow_tf32 = False\n"
            "print(json.dumps([census.stack_words(), census.line(), torch.__version__, str(torch.version.cuda or "
            "'none'), platform.python_version()]))\n",
            PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128",
        )
        words, line, tv, cv, pv = out
        m = TAIL_RE.search(line)
        self.assertIsNotNone(m, line)
        self.assertTrue(line.endswith(" " + words), line)
        self.assertEqual(
            (m["torch"], m["cuda"], m["py"], m["cudnn_tf32"], m["alloc_conf"], m["seed"]),
            (tv, cv, pv, "0", "max_split_size_mb:128", "5"),
        )
        self.assertRegex(m["tf32"], r"^[01]/(highest|high|medium)$")
        self.assertIn(m["compile"], ("off",))


class TestLinesStartAtColumnZero(unittest.TestCase):
    """Check that log lines start on a new line after a tqdm bar."""

    FRAG = (
        "[Step 1/1] design - Predicting DataLoader 0: :  33%|\u2588\u2588\u2588\u258e      | 1/3 "
        "[00:29<00:59,  0.03it/s]"
    )
    CODE = (
        "import json, sys, types, torch\n"
        "from unittest import mock\n"
        "from boltzgen_opt import census, report\n"
        "census.arm(sys.argv[1])\n"
        "import boltzgen.model.models.boltz as bz\n"
        "m = bz.Boltz(); m.current_checkpoint_index = -1; m.checkpoint_paths = []\n"
        "def bar(): sys.stderr.write('\\r' + sys.argv[2]); sys.stderr.flush()  # Mimic a tqdm refresh, which has no "
        "line feed.\n"
        "bar(); m.predict_step({'x': 1}, 0)\n"
        "bar(); m.predict_step({'x': 2}, 1)\n"
        "bar(); report.emit({'active': True, 'mode': 'exact', 'form': 'process', 'switches': 'BG_GRAPH=graph', "
        "'boltzgen_version': '0.3.2', 'gpu': None, 'levers_applied': ['inproc'], 'levers_fallback': [], 'dropped': "
        "[]})\n"
        "bar(); report.say(report.not_active_line('mode exact routes through the cuEquivariance kernels and this "
        "process cannot provide them (test)'))\n"
        "cuda = types.SimpleNamespace(is_available=lambda: True, is_initialized=lambda: True, current_device=lambda: "
        "0, synchronize=lambda: None,\n"
        "                             max_memory_allocated=lambda dev=None: 2 ** 30, max_memory_reserved=lambda "
        "dev=None: 2 ** 31,\n"
        "                             memory_allocated=lambda dev=None: 2 ** 29, memory_reserved=lambda dev=None: 2 "
        "** 30, reset_peak_memory_stats=lambda dev=None: None)\n"
        "bar()\n"
        "with mock.patch.object(torch, 'cuda', cuda):\n"
        "    census.print_line()\n"
    )

    def test_bar_fragments_never_glue_a_line(self):
        tmp = tempfile.mkdtemp(prefix="bgopt_col0_")
        try:
            site = _stubs.materialize(tmp)
            pl = census.payload("off", "on", step="design", item="x", seed=1)
            rc, so, se = _stubs.run_py(self.CODE, _stubs.clean_env(site), args=[pl, self.FRAG])
            self.assertEqual(rc, 0, se[-1500:])
            lines = se.split("\n")
            self.assertEqual(len(census.parse_lines(lines)), 1)
            self.assertEqual(len(census.parse_peak_lines(lines)), 1)
            self.assertEqual(
                sum(1 for l in lines if re.match(r"^\[boltzgen-opt\] ACTIVE mode=exact .* fallbacks=none$", l)), 1
            )
            self.assertEqual(
                sum(
                    1
                    for l in lines
                    if re.match(
                        r"^\[boltzgen-opt\] NOT ACTIVE: mode exact routes through the cuEquivariance kernels and this process cannot provide them \(test\)$",
                        l,
                    )
                ),
                1,
            )
            frags = [l for l in lines if "it/s]" in l]
            self.assertEqual(len(frags), 5, se[-1500:])
            self.assertFalse([l for l in frags if "[boltzgen-opt" in l])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestActiveLineNamesFallbacks(unittest.TestCase):
    def test_last_word(self):
        rep = {
            "active": True,
            "mode": "exact",
            "form": "inproc",
            "switches": "BG_GRAPH=graph",
            "boltzgen_version": "0.3.2",
            "gpu": None,
            "levers_applied": ["inproc", "graph_sampler"],
            "levers_fallback": [],
            "dropped": [],
        }
        self.assertTrue(
            report.activation_line(rep).endswith(" levers=inproc,graph_sampler fallbacks=none"),
            report.activation_line(rep),
        )
        rep = dict(rep, levers_fallback=["hoist", "fastinit"], partial=True)
        line = report.activation_line(rep)
        self.assertTrue(line.endswith(" fallbacks=hoist,fastinit"), line)
        self.assertIn(" fallback=hoist,fastinit ", line)
        self.assertNotIn("fallbacks=", report.activation_line(dict(rep, active=False, reason="x")))


if __name__ == "__main__":
    unittest.main()
