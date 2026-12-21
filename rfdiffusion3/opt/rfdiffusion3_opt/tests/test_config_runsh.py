"""Tests for configs/h100.env and run.sh, without a GPU or upstream package."""

import atexit
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

from .. import registry, stack
from . import _fixtures as fx

TREE = registry.tree_home()
_FAKE_TORCH_DIR = tempfile.mkdtemp(prefix="rfd3_test_config_fake_torch_")
atexit.register(shutil.rmtree, _FAKE_TORCH_DIR, ignore_errors=True)
fx.fake_torch(_FAKE_TORCH_DIR, cuda="13.0", sm=(9, 0))


def _bash(script, env=None, cwd=None):
    base = {k: v for k, v in os.environ.items() if k not in stack.lever_names() and k not in stack.PACKAGE_ENV}
    base["PATH"] = os.path.dirname(sys.executable) + os.pathsep + base.get("PATH", "")
    base["PYTHONPATH"] = _FAKE_TORCH_DIR + (os.pathsep + base["PYTHONPATH"] if base.get("PYTHONPATH") else "")
    if env:
        base.update(env)
    return subprocess.run(["bash", "-c", script], env=base, capture_output=True, text=True, cwd=cwd or TREE)


class TestConfig(unittest.TestCase):
    def test_config_fills_only_deployment_parameters(self):
        td = tempfile.mkdtemp(prefix="rfd3_test_config_tmp_")
        self.addCleanup(shutil.rmtree, td, ignore_errors=True)
        r = _bash("source configs/h100.env && env | sort", env={"TMPDIR": td})
        self.assertEqual(r.returncode, 0, r.stderr)
        got = dict(l.split("=", 1) for l in r.stdout.splitlines() if "=" in l)
        self.assertEqual(os.path.realpath(got["MODEL_OPT"]), os.path.realpath(TREE))
        self.assertEqual(got["MODEL_OPT_TARGET_GPU"], "H100")
        self.assertNotIn("RFD3_CKPT", got)
        self.assertNotIn("FOUNDRY_CHECKPOINT_DIRS", got)
        self.assertNotIn("MODEL_OPT_JIT_ROOT", got)
        self.assertRegex(got["MODEL_OPT_STACK_KEY"], r"^torch[0-9.]+-cu130-sm90$")
        scratch = os.path.join(td, "model_opt_jit-uid%d" % os.getuid())
        self.assertEqual(
            [got.get(v) for v in ("TRITON_CACHE_DIR", "TORCH_EXTENSIONS_DIR", "TORCHINDUCTOR_CACHE_DIR")],
            [f"{scratch}/{got['MODEL_OPT_STACK_KEY']}/{c}" for c in ("triton", "torch_extensions", "inductor")],
        )
        self.assertEqual(os.stat(scratch).st_mode & 0o777, 0o700)
        self.assertFalse(os.path.islink(scratch))
        self.assertEqual(os.lstat(scratch).st_uid, os.getuid())
        self.assertEqual(got["PYTHONDONTWRITEBYTECODE"], "1")
        self.assertEqual(got["PYTORCH_CUDA_ALLOC_CONF"], "expandable_segments:True")
        for name in list(stack.lever_names()) + list(stack.upstream_switches()):
            self.assertNotIn(name, got, name)
        self.assertNotIn("RFDIFFUSION3_STOCK_PYTHON", got)

    def test_config_keeps_preset_values(self):
        r = _bash(
            "source configs/h100.env && echo $RFD3_CKPT $FOUNDRY_CHECKPOINT_DIRS "
            "$MODEL_OPT_TARGET_GPU $TRITON_CACHE_DIR",
            env={"RFD3_CKPT": "/data/rfd3_latest.ckpt", "MODEL_OPT_TARGET_GPU": "H200", "TRITON_CACHE_DIR": "/tmp/tc"},
        )
        self.assertEqual(r.stdout.split(), ["/data/rfd3_latest.ckpt", "/data", "H200", "/tmp/tc"])
        r = _bash(
            "source configs/h100.env && echo $TRITON_CACHE_DIR $TORCH_EXTENSIONS_DIR $TORCHINDUCTOR_CACHE_DIR",
            env={"MODEL_OPT_JIT_ROOT": "/tmp/jc"},
        )
        key = _bash("source configs/h100.env && echo $MODEL_OPT_STACK_KEY").stdout.strip()
        self.assertEqual(
            r.stdout.split(), [f"/tmp/jc/{key}/triton", f"/tmp/jc/{key}/torch_extensions", f"/tmp/jc/{key}/inductor"]
        )
        r = _bash(
            "source configs/h100.env && echo $TRITON_CACHE_DIR $TORCHINDUCTOR_CACHE_DIR",
            env={"MODEL_OPT_JIT_ROOT": "/tmp/jc", "TRITON_CACHE_DIR": "/tmp/tc"},
        )
        self.assertEqual(r.stdout.split(), ["/tmp/tc", f"/tmp/jc/{key}/inductor"])

    def test_config_keys_an_unwritable_or_unset_root_under_a_per_user_scratch_root(self):
        """Check that caches fall back to a private per-user scratch directory."""
        # Make `mkdir -p` fail on MODEL_OPT_JIT_ROOT, as on a read-only mount.
        shim = (
            'mkdir() { [ "${1-}" != -p ] || [ "${2-}" != "$MODEL_OPT_JIT_ROOT" ] || return 1; command mkdir "$@"; }; '
        )
        key = _bash("source configs/h100.env && echo $MODEL_OPT_STACK_KEY").stdout.strip()
        with tempfile.TemporaryDirectory() as td:
            scratch = os.path.join(td, "model_opt_jit-uid%d" % os.getuid())
            r = _bash(
                shim + 'source configs/h100.env && echo "$MODEL_OPT_JIT_ROOT ${TRITON_CACHE_DIR:-unset} '
                '${TORCH_EXTENSIONS_DIR:-unset} ${TORCHINDUCTOR_CACHE_DIR:-unset}"',
                env={"MODEL_OPT_JIT_ROOT": "/ro/root", "TMPDIR": td},
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(
                r.stdout.split(),
                [
                    "/ro/root",
                    f"{scratch}/{key}/triton",
                    f"{scratch}/{key}/torch_extensions",
                    f"{scratch}/{key}/inductor",
                ],
            )
            self.assertEqual(os.stat(scratch).st_mode & 0o777, 0o700)
            self.assertFalse(os.path.islink(scratch))
            os.rmdir(scratch)
            bait = os.path.join(td, "bait")
            os.mkdir(bait)
            os.symlink(bait, scratch)
            r = _bash(
                shim + 'source configs/h100.env && echo "$MODEL_OPT_JIT_ROOT ${TRITON_CACHE_DIR:-unset} '
                '${TORCH_EXTENSIONS_DIR:-unset} ${TORCHINDUCTOR_CACHE_DIR:-unset}"',
                env={"MODEL_OPT_JIT_ROOT": "/ro/root", "TMPDIR": td},
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(r.stdout.split(), ["/ro/root", "unset", "unset", "unset"])
            self.assertIn(f"can't use {scratch} as", r.stderr)
            self.assertEqual(os.listdir(bait), [])
            r = _bash(
                'source configs/h100.env && echo "${MODEL_OPT_JIT_ROOT:-unset} ${TRITON_CACHE_DIR:-unset} '
                '${TORCH_EXTENSIONS_DIR:-unset} ${TORCHINDUCTOR_CACHE_DIR:-unset}"',
                env={"TMPDIR": td},
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(r.stdout.split(), ["unset", "unset", "unset", "unset"])
            self.assertIn(f"can't use {scratch} as", r.stderr)
            self.assertEqual(os.listdir(bait), [])
            os.remove(scratch)
            os.mkdir(scratch)
            os.chmod(scratch, 0o770)
            r = _bash('source configs/h100.env && echo "${TRITON_CACHE_DIR:-unset}"', env={"TMPDIR": td})
            self.assertEqual((r.returncode, r.stdout.split()), (0, ["unset"]))
            self.assertIn(f"can't use {scratch} as", r.stderr)

    def test_config_refuses_without_the_package(self):
        with tempfile.TemporaryDirectory() as td:
            py = fx.make_venv(td, os.path.join(td, "empty"))
            os.makedirs(os.path.join(td, "empty"), exist_ok=True)
            import glob

            pth = glob.glob(os.path.join(td, "venv", "lib", "python*", "site-packages", "fake_stock.pth"))[0]
            open(pth, "w").write(os.path.join(td, "empty") + "\n")
            r = subprocess.run(
                ["bash", "-c", "source configs/h100.env; echo rc=$?"],
                env={
                    "PATH": os.path.dirname(py) + os.pathsep + os.environ.get("PATH", ""),
                    "HOME": os.environ.get("HOME", "/tmp"),
                },
                capture_output=True,
                text=True,
                cwd=TREE,
            )
            self.assertIn("rc=3", r.stdout)
            self.assertIn("configs/h100.env: can't import rfdiffusion3_opt", r.stderr)
            self.assertNotIn("Traceback", r.stderr)


class TestRunSh(unittest.TestCase):
    def test_usage_and_mode_rules(self):
        r = _bash("./run.sh")
        self.assertEqual(r.returncode, 2)
        header = open(os.path.join(TREE, "run.sh"), encoding="utf-8").read().splitlines()
        header = header[1 : header.index("set -euo pipefail")]
        self.assertEqual(r.stderr.splitlines()[-len(header) :], [l[2:] for l in header])
        self.assertIn("Exit codes:", r.stderr)
        r = _bash("./run.sh predict")
        self.assertEqual(r.returncode, 2)
        r = _bash("./run.sh check --config nosuch")
        self.assertEqual(r.returncode, 2)
        self.assertIn("no such config", r.stderr)

    @fx.without_rfd3()
    def test_pins_are_a_report_the_interpreter_is_the_gate(self):
        r = _bash("./run.sh check --mode exact")
        self.assertEqual(r.returncode, 3, r.stderr)
        self.assertIn("check_pins: rc-foundry is not installed. Expected version 0.2.1.dev13+g4010e3e2e from", r.stderr)
        self.assertIn("[rfdiffusion3-opt] PINS rc-foundry is not installed", r.stderr)
        self.assertIn("[rfdiffusion3-opt] PINS RFdiffusion3 (the rfd3 package) is not installed", r.stderr)
        self.assertIn(
            "DRY-RUN mode=exact env=RFD3_HOIST=1,RFD3_FZT=1,RFD3_CUDAGRAPH=1,RFD3_INIT_CHUNK=1 "
            "interpreter=not-installed(no target files)",
            r.stderr,
        )
        self.assertIn("would_refuse=\"the kit's patches are missing", r.stderr)
        r = _bash("./run.sh check --mode off")
        self.assertEqual(r.returncode, 3, r.stderr)
        self.assertIn("DRY-RUN mode=off env=none interpreter=not-installed(no target files)", r.stderr)
        self.assertIn("(see STOCK.md). Details: rc-foundry is not installed", r.stderr)
        self.assertNotIn("NOT STOCK", r.stderr)

    def test_stock_route_reaches_the_package_on_a_pristine_interpreter(self):
        with tempfile.TemporaryDirectory() as td:
            site = fx.make_site(td, "pristine")
            py = fx.make_venv(td, site)
            env = {
                "RFDIFFUSION3_STOCK_PYTHON": py,
                "MODEL_OPT": TREE,
                "PYTHONPATH": site,
                "PATH": os.path.dirname(py) + os.pathsep + os.environ.get("PATH", ""),
            }
            r = _bash("./run.sh check --mode off", env=env)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("DRY-RUN mode=off", r.stderr)
            self.assertRegex(r.stderr, r"mode off: found an unpatched RFdiffusion3 for \S+\.\n")
            self.assertIn(
                "rc-foundry 0.2.1.dev13+g4010e3e2e (from commit "
                "4010e3e2e7350edada3e25a45c908c6bf407df4d) is the expected build.",
                r.stderr,
            )
            # run.sh has no mode list, so the package rejects invalid modes.
            r = _bash("./run.sh check --mode turbo", env=env)
            self.assertEqual(r.returncode, 2, r.stderr)
            self.assertIn("invalid choice: 'turbo'", r.stderr)
            r = _bash("./run.sh check --mode other", env=env)
            self.assertEqual(r.returncode, 2, r.stderr)
            self.assertIn("invalid choice: 'other'", r.stderr)
            self.assertNotIn("DRY-RUN", r.stderr)
            r = _bash("./run.sh check --mode off", env=dict(env, RFDIFFUSION3_OPT="exact"))
            self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
