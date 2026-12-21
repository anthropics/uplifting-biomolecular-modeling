"""Check the bundled kit files, pinned dependencies and configs."""

import os
import re
import unittest

from boltzgen_opt import codes, modes, report, stack, stock_design

HOME = stack.opt_home()
TREE = stack.tree_home()


class TestTreeAndPins(unittest.TestCase):
    def test_carried_kit_dirs_are_present_with_their_launch_files(self):
        self.assertEqual(len(modes.KITS), 5)
        for rel in modes.KITS:
            self.assertTrue(os.path.isdir(stack.kit_dir(rel)), rel)
            self.assertTrue(os.path.isdir(stack.kit_src(rel)), rel)
            self.assertEqual(stack.kit_missing(rel), [], rel)
        self.assertEqual(set(stack.KIT_LAUNCH_FILES), {modes.KIT_STEP_RUNNER, modes.KIT_INFERENCE})
        self.assertEqual(stack.KIT_LAUNCH_FILES[modes.KIT_STEP_RUNNER], (modes.RUNNER,))
        self.assertEqual(
            stack.KIT_LAUNCH_FILES[modes.KIT_INFERENCE],
            (
                modes.SITECUSTOMIZE,
                os.path.join("src", "bg_inproc.py"),
                os.path.join("src", "bg_hook.py"),
                os.path.join("src", "bg_graph_patch.py"),
            ),
        )
        self.assertEqual(
            sorted(os.listdir(os.path.join(HOME, "forward"))),
            ["fast_inference", "fast_levers", "size_levers", "step_runner"],
        )
        self.assertEqual(sorted(os.listdir(os.path.join(HOME, "host"))), ["writer_levers"])

    def test_carried_kit_dirs_hold_sources_a_readme_and_the_example_input(self):
        self.assertEqual(set(os.listdir(os.path.join(HOME, modes.KIT_STEP_RUNNER))) - {"README.md"}, {"src"})
        self.assertEqual(set(os.listdir(os.path.join(HOME, modes.KIT_INFERENCE))) - {"README.md"}, {"src", "tests"})
        self.assertEqual(sorted(os.listdir(os.path.join(HOME, modes.KIT_INFERENCE, "tests"))), ["specs"])
        self.assertEqual(
            sorted(os.listdir(os.path.join(HOME, modes.KIT_INFERENCE, "tests", "specs"))),
            ["NOTICE", "PDL1_IgV_Q9NZQ7_18-132.pdb", "pdl1_ref.yaml"],
        )
        for rel in (modes.KIT_SIZE_LEVERS, modes.KIT_FAST_LEVERS, modes.KIT_HOST_LEVERS):
            self.assertEqual(sorted(os.listdir(os.path.join(HOME, rel))), ["src"], rel)

    def test_stock_wheel_is_present_at_the_pinned_size(self):
        st = os.path.join(TREE, "stock")
        pins = stack.pins()
        wheel_path = os.path.join(st, os.path.basename(pins["wheel"]["file"]))
        self.assertTrue(os.path.isfile(wheel_path), wheel_path)
        self.assertEqual(pins["wheel"]["bytes"], os.path.getsize(wheel_path))
        self.assertIn(pins["boltzgen_version"], os.path.basename(wheel_path))

    def test_touched_modules_are_present_in_stock_src(self):
        st = os.path.join(TREE, "stock")
        pins = stack.pins()
        for rel in pins["touched_modules"]:
            self.assertTrue(os.path.isfile(os.path.join(st, "src", rel)), rel)
        self.assertTrue(
            {
                "boltzgen/model/models/boltz.py",
                "boltzgen/task/predict/predict.py",
                "boltzgen/model/modules/diffusion.py",
                "boltzgen/model/modules/encoders.py",
                "boltzgen/model/modules/transformers.py",
                "boltzgen/task/predict/writer.py",
            }
            <= set(pins["touched_modules"])
        )

    def test_weights_pins_name_six_files_with_digests(self):
        pins = stack.pins()
        self.assertEqual(len(pins["weights"]["files"]), 6)
        for row in pins["weights"]["files"]:
            self.assertRegex(row["sha256"], r"^[0-9a-f]{64}$", row["file"])

    def test_environment_lock_is_the_pinned_stack(self):
        pins = stack.pins()
        sor = pins["stack_of_record"]
        lock = {}
        for line in open(os.path.join(TREE, "environment", "requirements.lock"), encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#") and "==" in line:
                k, v = line.split("==", 1)
                lock[k.lower().replace("_", "-")] = v
        self.assertNotIn("torch", lock)
        self.assertTrue(sor["torch"].endswith("+cu" + sor["cuda"].replace(".", "")))
        self.assertEqual(lock["boltzgen"], pins["boltzgen_version"])
        for k in ("numpy", "numba"):
            self.assertEqual(lock[k], sor[k], k)
        urls = [
            l.strip()
            for l in open(os.path.join(TREE, "environment", "requirements.lock"), encoding="utf-8")
            if " @ " in l and not l.startswith("#")
        ]
        self.assertEqual(sorted(u.split(" @ ")[0] for u in urls), ["torch", "triton"])
        tri = [u for u in urls if u.startswith("triton @ ")][0]
        self.assertRegex(
            tri,
            r"^triton @ https://download\.pytorch\.org/whl/triton-%s-cp311-cp311-\S+x86_64\.whl#sha256=[0-9a-f]{64}$"
            % re.escape(sor["triton"]),
        )
        self.assertEqual(lock["pytorch-lightning"], sor["pytorch_lightning"])
        for k in ("cuequivariance", "cuequivariance-torch", "cuequivariance-ops-torch-cu13", "cuequivariance-ops-cu13"):
            # The pin is the version followed by a description.
            self.assertEqual(lock[k], sor["cuequivariance"].split(" ", 1)[0], k)
        self.assertEqual(
            set(sor["freeze_deviation"]["added"])
            - set(l.strip() for l in open(os.path.join(TREE, "environment", "requirements.lock"), encoding="utf-8")),
            set(),
        )
        self.assertEqual(sor["python"], "3.11")

    def test_environment_dockerfile_builds_the_pinned_stack(self):
        pins = stack.pins()
        sor = pins["stack_of_record"]
        df = open(os.path.join(TREE, "environment", "Dockerfile"), encoding="utf-8").read()
        m = re.search(r"^FROM (\S+)$", df, re.M)
        self.assertIsNotNone(m)
        self.assertTrue(
            m.group(1).startswith(f"nvidia/cuda:{sor['cuda']}.") and "-base-ubuntu22.04" in m.group(1), m.group(1)
        )
        self.assertRegex(df, r"cpython-%s\.\d+\+" % re.escape(sor["python"]))
        self.assertIn("COPY boltzgen/environment/requirements.lock ", df)
        self.assertIn(f"COPY boltzgen/{pins['wheel']['file']} ", df)
        self.assertNotIn("index-url", df)  # Package indexes are chosen per line in the lock file.
        self.assertIn("pip install --no-cache-dir --no-deps -r /tmp/stack.txt", df)
        self.assertIn("RUN bash run.sh install", df)
        # Weight paths, cache paths and thread counts are not baked into the image.
        self.assertNotRegex(df, r"(?m)^ENV .*(BOLTZGEN_CACHE|MODEL_OPT_JIT_ROOT|NUM_THREADS)")
        self.assertRegex(
            open(os.path.join(TREE, "environment", "apptainer.def"), encoding="utf-8").read(),
            r"(?m)^From: boltzgen-kit:",
        )

    def test_lock_carries_the_pinned_deviation(self):
        sor = stack.pins()["stack_of_record"]
        self.assertEqual(sor["freeze"], "environment/requirements.lock")
        lines = [
            l.strip()
            for l in open(os.path.join(TREE, sor["freeze"]), encoding="utf-8")
            if l.strip() and not l.startswith("#")
        ]
        self.assertFalse(
            [l for l in lines if l.startswith("-")], "no pip option lines: the index choice is per line, by URL"
        )
        dev = sor["freeze_deviation"]
        removed, added = list(dev["removed"]), list(dev["added"])
        tooling = [l for l in lines if l.split("==")[0] in ("pip", "setuptools", "wheel")]
        self.assertEqual(len(tooling), 3)
        self.assertEqual(len(lines) - len(tooling), 103 - len(removed) + len(added))
        self.assertTrue(set(added) <= set(lines) and not set(removed) & set(lines))
        self.assertTrue(all("-cu12" not in l for l in lines))
        torch = [l for l in lines if re.match(r"torch( @ |==)", l)]
        self.assertEqual(len(torch), 1)
        m = re.match(
            r"torch @ https://download\.pytorch\.org/whl/cu(\d+)/torch-([0-9.]+)%2Bcu\1-cp311-cp311-manylinux_2_28_x86_64\.whl#sha256=[0-9a-f]{64}$",
            torch[0],
        )
        self.assertIsNotNone(m, torch[0])
        self.assertEqual(f"{m.group(2)}+cu{m.group(1)}", sor["torch"])
        self.assertEqual(m.group(1), sor["cuda"].replace(".", ""))

    def test_seed_line_is_the_kits_own(self):
        self.assertEqual(
            stock_design.SEED_LINE,
            "pl.seed_everything(seed, workers=True); random.seed(seed); np.random.seed(seed % "
            "(2**32)); torch.manual_seed(seed)",
        )
        inproc = open(os.path.join(HOME, modes.KIT_INFERENCE, "src", "bg_inproc.py"), encoding="utf-8").read()
        for stmt in stock_design.SEED_LINE.split("; "):
            self.assertIn(stmt.replace("(seed", "(step_seed"), inproc, stmt)

    def test_pth_and_backend(self):
        pth = open(os.path.join(HOME, "boltzgen_opt_autoload.pth"), encoding="utf-8").read().splitlines()
        self.assertEqual(
            pth[0],
            f"# opt_core autoload guard: package=boltzgen_opt env={modes.ENV} tag={report.TAG} "
            f"exit={codes.EXIT_NOT_ACTIVE}",
        )
        self.assertEqual(len(pth), 2)
        self.assertIn("import boltzgen_opt._autoload", pth[1])
        backend = os.path.join(HOME, "_build_backend.py")
        self.assertTrue(os.path.isfile(backend))
        pyproject = open(os.path.join(HOME, "pyproject.toml"), encoding="utf-8").read()
        self.assertIn('classifiers = ["Private :: Do Not Upload"]', pyproject)
        self.assertIn("dependencies = []", pyproject)
        self.assertIn('boltzgen-opt = "boltzgen_opt.__main__:main"', pyproject)

    def test_no_lever_switches_in_configs(self):
        names = sorted(os.listdir(os.path.join(TREE, "configs")))
        self.assertEqual(names, ["a100.env", "h100.env", "h200.env"])
        for name in names:
            cfg = open(os.path.join(TREE, "configs", name), encoding="utf-8").read()
            exports = "\n".join(ln for ln in cfg.splitlines() if not ln.lstrip().startswith("#"))
            for bad in (
                "BG_GRAPH", "XA_FAST_INIT", "XA_HOIST", "SZ_TD_CHUNK", "FL_COND_DEDUP", "HL_ASYNC_WRITER",
                "BOLTZGEN_OPT=", "PYTHONPATH",
            ):
                self.assertNotIn(bad, exports, f"{name}: {bad}")
            self.assertNotRegex(
                exports, r"(?m)^export (BG_|XA_|SZ_|FL_|HL_)", f"{name}: a lever switch exported by the config"
            )

    def test_python_floor_is_the_upstream_wheels(self):
        pyproject = open(os.path.join(HOME, "pyproject.toml"), encoding="utf-8").read()
        m = re.search(r'requires-python = "([^"]+)"', pyproject)
        self.assertEqual(m.group(1), stack.pins()["wheel_requires"]["python"])


if __name__ == "__main__":
    unittest.main()
