"""Tests for `run.sh install`, the weights checksum check and the environment recipe.

CPU only, no network.
"""

import copy
import hashlib
import io
import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
import unittest

from colabfold_opt import stack, weights

HERE = os.path.dirname(os.path.abspath(__file__))
OPT = os.path.dirname(os.path.dirname(HERE))
TREE = os.path.dirname(OPT)  # Kit root holding run.sh, stock/, opt/ and environment/.
RUN_SH = os.path.join(TREE, "run.sh")

STUB = """#!/bin/bash
# Stub interpreter: logs each call to $STUB_LOG and exits with the matching STUB_RC_* code.
[ "$1" != -IS ] || exit 0
printf '%s\\n' "$*" >> "$STUB_LOG"
case "$*" in
  *"-I -c import os,sys"*) exit "${STUB_RC_PROBE:-1}" ;;
  *"-m pip install"*) exit "${STUB_RC_PIP:-0}" ;;
  *"check_pins.py"*) exit "${STUB_RC_PINS:-0}" ;;
  *"-m colabfold_opt.weights"*) exit "${STUB_RC_WEIGHTS:-0}" ;;
  *) exit 0 ;;
esac
"""


class InstallVerbArguments(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="colabfold_install_verb_")
        bindir = os.path.join(self.tmp, "bin")
        os.makedirs(bindir)
        stub = os.path.join(bindir, "python")
        with open(stub, "w") as fh:
            fh.write(STUB)
        os.chmod(stub, os.stat(stub).st_mode | stat.S_IEXEC)
        self.log = os.path.join(self.tmp, "calls.log")
        self.env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("COLABFOLD_OPT", "AF_PALLAS_ATTN", "MODEL_OPT", "STUB_"))
        }
        self.env["PATH"] = bindir + os.pathsep + self.env.get("PATH", "")
        self.env["STUB_LOG"] = self.log

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_sh(self, *args, **stub_rc):
        env = dict(self.env, **{k: str(v) for k, v in stub_rc.items()})
        if os.path.exists(self.log):
            os.remove(self.log)
        r = subprocess.run(["bash", RUN_SH, *args], capture_output=True, text=True, env=env, cwd=self.tmp)
        calls = open(self.log).read().splitlines() if os.path.exists(self.log) else []
        return r, calls

    def kinds(self, calls):
        out = []
        for c in calls:
            if "-I -c import os,sys" in c:
                out.append("probe")
            elif "-m pip install" in c:
                out.append("pip")
            elif "check_pins.py" in c:
                out.append("pins")
            elif "-m colabfold_opt.weights" in c:
                out.append("weights")
            else:
                out.append("other:" + c)
        return out

    def test_install_is_core_then_kit_editable_then_the_software_pins(self):
        r, calls = self.run_sh("install")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.kinds(calls), ["probe", "pip", "pins"])
        pip = calls[1]
        self.assertRegex(pip, r"-m pip install -e \S+/\.\./common/opt_core -e \S+/opt$")
        self.assertTrue(
            pip.split(" -e ")[1].startswith(TREE) and pip.split(" -e ")[2] == os.path.join(TREE, "opt"), pip
        )
        self.assertEqual(calls[2], f"-I {os.path.join(TREE, 'stock', 'check_pins.py')} --checks packages,files")

    def test_already_installed_from_this_tree_skips_pip(self):
        r, calls = self.run_sh("install", STUB_RC_PROBE=0)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.kinds(calls), ["probe", "pins"])
        self.assertIn("are already installed from", r.stdout)

    def test_weights_step_runs_after_the_pins_with_the_directory(self):
        r, calls = self.run_sh("install", "--weights", "/some/dir")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.kinds(calls), ["probe", "pip", "pins", "weights"])
        self.assertTrue(calls[3].endswith("-m colabfold_opt.weights /some/dir"), calls[3])
        r, calls = self.run_sh("install", "--weights=/eq/dir")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(calls[-1].endswith("-m colabfold_opt.weights /eq/dir"), calls[-1])

    def test_failures_exit_by_class_and_stop_the_sequence(self):
        r, calls = self.run_sh("install", STUB_RC_PIP=1)
        self.assertEqual(r.returncode, 1)
        self.assertEqual(self.kinds(calls), ["probe", "pip"])
        self.assertIn("the install failed", r.stderr)
        r, calls = self.run_sh("install", "--weights", "/d", STUB_RC_PINS=3)
        self.assertEqual(r.returncode, 3)
        self.assertEqual(self.kinds(calls), ["probe", "pip", "pins"])
        self.assertIn("do not match the required versions", r.stderr)
        r, calls = self.run_sh("install", "--weights", "/d", STUB_RC_WEIGHTS=1)
        self.assertEqual(r.returncode, 1)
        self.assertEqual(self.kinds(calls), ["probe", "pip", "pins", "weights"])

    def test_usage_refusals_call_nothing(self):
        for args, words in (
            (("install", "--config", "h100"), "install does not accept --config or --mode"),
            (("install", "--mode", "fast"), "install does not accept --config or --mode"),
            (("install", "--bogus"), "unknown argument '--bogus'"),
            (("install", "--weights"), "--weights requires a directory"),
            (("install", "--weights", "--other"), "--weights requires a directory"),
            (("install", "extra"), "unknown argument 'extra'"),
        ):
            r, calls = self.run_sh(*args)
            self.assertEqual(r.returncode, 2, (args, r.stderr))
            self.assertIn(words, r.stderr)
            self.assertEqual(calls, [], args)

    def test_usage_text_names_the_verb(self):
        r, _ = self.run_sh()
        self.assertEqual(r.returncode, 2)
        self.assertIn("run.sh install [--weights DIR]", r.stderr)


class WeightsDigestGate(unittest.TestCase):
    """Test `weights.fetch` with small fake weight files and a stub downloader."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="colabfold_weights_gate_")
        self.dir = os.path.join(self.tmp, "af2")
        self.real = json.load(open(os.path.join(TREE, "stock", "PINS.json")))
        self.saved = stack._CACHE.get("pins")
        self.fake = copy.deepcopy(self.real)
        self.bodies = {}
        for i, rel in enumerate(sorted(self.real["weights"]["files"])):
            body = (f"pinned parameters {i}\n" * 64).encode()
            self.bodies[rel] = body
            self.fake["weights"]["files"][rel] = {"bytes": len(body), "sha256": hashlib.sha256(body).hexdigest()}
        stack._CACHE["pins"] = self.fake
        stack._CACHE.pop("weights_sha256", None)
        self.marker_rel = self.real["weights"]["marker"]["file"]
        self.saved_root = os.environ.get("COLABFOLD_OPT_JIT_ROOT")
        os.environ["COLABFOLD_OPT_JIT_ROOT"] = os.path.join(self.tmp, "jit")
        self.fetched = []

    def tearDown(self):
        if self.saved is None:
            stack._CACHE.pop("pins", None)
        else:
            stack._CACHE["pins"] = self.saved
        stack._CACHE.pop("weights_sha256", None)
        shutil.rmtree(self.tmp, ignore_errors=True)
        if self.saved_root is None:
            os.environ.pop("COLABFOLD_OPT_JIT_ROOT", None)
        else:
            os.environ["COLABFOLD_OPT_JIT_ROOT"] = self.saved_root

    def route(self, bodies=None, marker=True, exc=None):
        """Return a stub downloader that writes `bodies` into `self.dir` and optionally creates the success marker."""

        def _route(model_type):
            self.fetched.append(model_type)
            if exc:
                raise exc
            for rel, body in (self.bodies if bodies is None else bodies).items():
                p = os.path.join(self.dir, rel)
                os.makedirs(os.path.dirname(p), exist_ok=True)
                with open(p, "wb") as fh:
                    fh.write(body)
            if marker:
                m = os.path.join(self.dir, self.marker_rel)
                os.makedirs(os.path.dirname(m), exist_ok=True)
                open(m, "w").close()

        return _route

    def fetch(self, route):
        out = io.StringIO()
        rc = weights.fetch(self.dir, route=route, out=out)
        return rc, out.getvalue()

    def test_empty_dir_fetches_through_upstream_then_every_file_is_pinned(self):
        rc, text = self.fetch(self.route())
        self.assertEqual(rc, 0, text)
        self.assertEqual(self.fetched, [self.real["weights"]["model_type"]])
        self.assertEqual(text.count("(pinned)"), 5)
        self.assertIn("WEIGHTS OK: 5/5", text)
        self.assertIn(f"export COLABFOLD_OPT_DATA_DIR={self.dir}", text)
        self.fetched.clear()
        rc, text = self.fetch(self.route(exc=AssertionError("must not be called")))
        self.assertEqual(rc, 0, text)
        self.assertEqual(self.fetched, [])
        self.assertIn("already downloaded", text)
        self.assertIn("WEIGHTS OK: 5/5", text)

    def test_a_file_off_its_pin_is_refused_by_name_and_left_in_place(self):
        bad_rel = sorted(self.bodies)[2]
        bodies = dict(self.bodies)
        bodies[bad_rel] = b"another checkpoint under the stock name\n"
        rc, text = self.fetch(self.route(bodies=bodies))
        self.assertEqual(rc, 1, text)
        self.assertIn(f"{bad_rel}: sha256 ", text)
        self.assertIn("does not match the expected checksum", text)
        self.assertRegex(text, r"REFUSED: 1 of 5 parameter files .* " + re.escape(bad_rel))
        self.assertNotIn("WEIGHTS OK", text)
        self.assertTrue(os.path.isfile(os.path.join(self.dir, bad_rel)))
        self.assertEqual(text.count("(pinned)"), 4)

    def test_marker_present_but_a_file_missing_is_refused_by_name_without_a_fetch(self):
        bodies = dict(self.bodies)
        missing = sorted(bodies)[0]
        del bodies[missing]
        self.route(bodies=bodies)("prime")
        self.fetched.clear()
        rc, text = self.fetch(self.route(exc=AssertionError("must not be called")))
        self.assertEqual(rc, 1, text)
        self.assertEqual(self.fetched, [])
        self.assertIn(f"{missing}: MISSING", text)
        self.assertIn("delete them", text)

    def test_upstream_failure_and_unfinished_transfer_are_relayed(self):
        rc, text = self.fetch(self.route(exc=RuntimeError("Error downloading files")))
        self.assertEqual(rc, 1)
        self.assertIn(
            "FAILED to download the alphafold2_multimer_v3 parameters: RuntimeError: Error downloading files", text
        )
        rc, text = self.fetch(self.route(marker=False))
        self.assertEqual(rc, 1)
        self.assertIn("was not created", text)

    def test_upstream_downloader_is_the_one_pins_cites(self):
        src = open(os.path.join(TREE, "stock", "src", "colabfold", "download.py"), encoding="utf-8").read()
        w = self.real["weights"]
        block = src.split(f'model_type == "{w["model_type"]}"', 1)[1].split("elif", 1)[0]
        self.assertIn(f'"{os.path.basename(w["marker"]["file"])}"', block)
        self.assertIn("success_marker", block)
        archive = re.search(r"colabfold's own fetch URL is (\S+\.tar)", w["source"]).group(1)
        self.assertIn(f'url = "https://storage.googleapis.com/alphafold/{archive}"', block)
        self.assertEqual(os.path.dirname(w["marker"]["file"]), "params")
        self.assertIn('params_dir = data_dir.joinpath("params")', src)
        self.assertNotRegex(open(weights.__file__, encoding="utf-8").read(), r"https?://")


class EnvironmentRecipe(unittest.TestCase):
    def test_dockerfile_builds_the_pinned_stack(self):
        pins = json.load(open(os.path.join(TREE, "stock", "PINS.json")))
        df = open(os.path.join(TREE, "environment", "Dockerfile"), encoding="utf-8").read()
        base = re.search(r"(?m)^FROM (\S+)$", df).group(1)
        self.assertEqual(base, f"nvidia/cuda:{pins['stack']['cuda_base_image']}-runtime-ubuntu22.04")
        self.assertIn(f"cpython-{pins['image']['python_version']}+", df)
        self.assertEqual(pins["stack"]["python"], pins["image"]["python_version"])
        self.assertIn("COPY colabfold/environment/requirements.lock ", df)
        self.assertRegex(df, r"(?m)^COPY colabfold/stock/\*\.whl /tmp/stock/$")
        self.assertIn("pip install --no-cache-dir --no-deps /tmp/stock/*.whl", df)
        self.assertEqual(
            sorted(f for f in os.listdir(os.path.join(TREE, "stock")) if f.endswith(".whl")),
            sorted(
                os.path.basename(pins["upstream"][k]["wheel"]["file"]) for k in ("colabfold", "alphafold_colabfold")
            ),
        )
        self.assertRegex(df, r"(?m)^RUN bash run\.sh install$")
        env = dict(re.findall(r"(?m)^(?:ENV | +)([A-Z_]+)=(\S+?)(?: \\)?$", df))
        for k in (
            "JAX_PLATFORMS",
            "JAX_COMPILATION_CACHE_DIR",
            "XLA_PYTHON_CLIENT_MEM_FRACTION",
            "TF_FORCE_UNIFIED_MEMORY",
            "PYTHONHASHSEED",
            "CFLAGS",
        ):
            self.assertIn(k, env, k)
        self.assertEqual(env, pins["image"]["env"])
        for k in env:
            self.assertNotRegex(k, r"NUM_THREADS|^PYTHONPATH$|COLABFOLD_OPT_DATA_DIR|JIT_ROOT", k)
        self.assertRegex(
            open(os.path.join(TREE, "environment", "apptainer.def"), encoding="utf-8").read(),
            r"(?m)^From: colabfold-kit:",
        )

    def test_lock_restates_the_pinned_packages(self):
        pins = json.load(open(os.path.join(TREE, "stock", "PINS.json")))
        lock = {}
        for line in open(os.path.join(TREE, "environment", "requirements.lock"), encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#"):
                name, _, version = line.partition("==")
                lock[name.lower().replace("_", "-")] = version
        self.assertEqual(pins["freeze"], {"file": "environment/requirements.lock", "packages": len(lock)})
        for name in pins["check_packages"]:
            self.assertIn(name.lower().replace("_", "-"), lock, name)
        self.assertEqual(lock["colabfold"], pins["upstream"]["colabfold"]["version"])
        self.assertEqual(lock["alphafold-colabfold"], pins["upstream"]["alphafold_colabfold"]["version"])
        self.assertEqual([f for f in os.listdir(os.path.join(TREE, "stock")) if "freeze" in f], [])
        self.assertEqual(
            [f for f in os.listdir(os.path.join(TREE, "environment")) if f.startswith("requirements")],
            ["requirements.lock"],
        )


if __name__ == "__main__":
    unittest.main()
