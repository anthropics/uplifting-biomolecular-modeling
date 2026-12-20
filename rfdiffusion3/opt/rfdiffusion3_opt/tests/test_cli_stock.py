"""End-to-end tests of the CLI and the `off` mode runner.

Uses fake rfd3 installs and a stub `rfd3.cli:app`.
"""

import gzip
import json
import os
import sys
import tempfile
import unittest

from .. import cli, manifest, modes, registry, settings, stock_design
from . import _fixtures as fx


def _design(d, base, cif: bytes, meta: dict, mtime: int):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, base + ".cif.gz"), "wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=mtime) as fh:
            fh.write(cif)
    json.dump(meta, open(os.path.join(d, base + ".json"), "w"))


class TestRunParameters(unittest.TestCase):
    def test_the_line_restates_no_stock_default(self):
        """Check that `settings.line` passes the caller's arguments through unchanged."""
        import tarfile

        with tarfile.open(fx.ARCHIVE, "r:gz") as tf:
            y = (
                tf.extractfile(fx.ARCHIVE_PREFIX + "models/rfd3/configs/inference_engine/rfdiffusion3.yaml")
                .read()
                .decode()
            )
        vals = {}
        for line in y.splitlines():
            t = line.split("#")[0].strip()
            if ":" in t and not t.endswith(":"):
                k, v = t.split(":", 1)
                vals[k.strip()] = v.strip()
        self.assertTrue(vals["diffusion_batch_size"].isdigit(), vals["diffusion_batch_size"])
        self.assertEqual(vals["compile_model"].lower(), "false")
        self.assertEqual(
            settings.line(["inputs=/s.json", "out_dir=/o", "seed=1", "ckpt_path=/c.ckpt"]),
            ["rfd3", "design", "inputs=/s.json", "out_dir=/o", "seed=1", "ckpt_path=/c.ckpt"],
        )
        self.assertEqual(settings.line(["inputs=A11-20,B5", "+x=1"]), ["rfd3", "design", "inputs=A11-20,B5", "+x=1"])


class TestDesignRoutes(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.bin = fx.fake_gpu(os.path.join(self.td.name, "bin"))
        self.patched = fx.make_site(os.path.join(self.td.name, "p"), "patched")
        self.pristine = fx.make_site(os.path.join(self.td.name, "s"), "pristine")
        fx.stub_cli(self.patched)
        fx.stub_cli(self.pristine)
        self.spec = fx.fake_spec(os.path.join(self.td.name, "public.json"))
        self.ckpt = os.path.join(self.td.name, "fake.ckpt")
        open(self.ckpt, "wb").write(b"not a checkpoint")
        # Unpatched upstream venv, needed since `off` mode runs Python in isolated mode.
        self.stockpy = fx.make_venv(self.td.name, self.pristine)

    def tearDown(self):
        self.td.cleanup()

    def _design(self, site, mode, extra=(), env=None, out="out", python=None):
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
        r = fx.run_cli(args, site, env=env, bin_dir=self.bin, python=python)
        return r, out_dir

    def test_off_route_on_the_pristine_interpreter(self):
        r, out = self._design(self.pristine, "off", env={"RFD3_HOIST": "1"}, python=self.stockpy)
        self.assertEqual(r.returncode, 0, r.stderr)
        seen = json.load(open(os.path.join(out, "cli_seen.json")))
        self.assertEqual(seen["argv"][:1], ["design"])
        # Caller's arguments in order, then `ckpt_path=` from `--ckpt`.
        self.assertEqual(
            seen["argv"][1:],
            [f"inputs={self.spec}", f"out_dir={out}", "diffusion_batch_size=2", f"ckpt_path={self.ckpt}"],
        )
        self.assertIsNone(seen["RFD3_HOIST"])
        self.assertIsNone(seen["RFDIFFUSION3_OPT"])
        self.assertNotIn("rfdiffusion3_opt.stack", seen["modules"])
        self.assertEqual(os.path.realpath(seen["python"]), os.path.realpath(self.stockpy))
        self.assertFalse(os.path.exists(os.path.join(out, "stock_env_proof.json")))
        proof = manifest.read(out)["stock_env_proof"]
        self.assertTrue(proof["ok"], proof)
        self.assertTrue(proof["pins"]["pristine"])
        self.assertEqual(proof["after"]["exit_code"], 0)
        # The 11 kit variables that must be absent do not include upstream's own.
        self.assertEqual(
            (proof["det"], proof["upstream_env"], len(proof["forbidden_names_checked"])), ({"level": 0}, {}, 11)
        )
        self.assertRegex(
            r.stderr,
            r"(?m)^\[rfdiffusion3-opt stock\] STOCK rc-foundry=0\.2\.1\.dev13\+g4010e3e2e tree=pristine python=\S+ forbidden_absent=11 upstream_env=none det=0$",
        )
        self.assertIn("design mode=off det=0 stock interpreter=", r.stderr)
        self.assertIn(
            f"--det 0 -- design inputs={self.spec} out_dir={out} diffusion_batch_size=2 ckpt_path={self.ckpt}", r.stderr
        )
        self.assertNotIn("] PINS ", r.stderr)
        man = manifest.read(out)
        self.assertEqual(man["mode"], "off")
        self.assertEqual(man["interpreter"]["label"], "pristine")
        self.assertEqual(man["settings"]["values"], {"diffusion_batch_size": "2"})
        self.assertEqual(
            man["spec"],
            {
                "value": self.spec,
                "is_file": True,
                "path": os.path.abspath(self.spec),
                "bytes": os.path.getsize(self.spec),
            },
        )
        cifs = [o for o in man["outputs"] if o["file"].endswith(".cif.gz")]
        self.assertEqual(sorted(cifs[0]), ["bytes", "file", "sha256"])
        self.assertEqual(cifs[0]["sha256"], registry.sha256_of(os.path.join(out, cifs[0]["file"])))
        self.assertEqual(man["checkpoint"]["sha256"], registry.sha256_of(self.ckpt))
        self.assertEqual(man["checkpoint"]["sha256_source"], "hashed")
        self.assertFalse(man["checkpoint"]["is_pinned_checkpoint"])
        self.assertEqual(len([o for o in man["outputs"] if o["file"].endswith(".cif.gz")]), 2)
        self.assertEqual(man["stock_env_proof"]["ok"], True)
        self.assertEqual(
            {k: man[k] for k in manifest.LEVER_KEYS},
            {
                "levers_applied": [],
                "levers_fallback": [],
                "levers_unavailable": [],
                "partial": False,
                "partial_reason": None,
                "allow_partial": False,
            },
        )
        # The same checkpoint again: its hash comes from the cache.
        r, out2 = self._design(self.pristine, "off", out="out2", python=self.stockpy)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(manifest.read(out2)["checkpoint"]["sha256_source"], "cache")
        self.assertEqual(manifest.read(out2)["checkpoint"]["sha256"], man["checkpoint"]["sha256"])

    def test_flags_and_routes(self):
        r, out = self._design(self.patched, "exact", extra=["--nosuch"])
        self.assertEqual(r.returncode, cli.EXIT_USAGE, r.stderr)
        self.assertIn("error: unrecognized arguments: --nosuch", r.stderr)
        self.assertFalse(os.path.isdir(out))
        self.assertEqual(cli.DESIGN_FLAGS, ("--mode", "--ckpt", "--det", "--allow-partial"))
        import argparse

        subs = next(a for a in cli.build_parser()._actions if isinstance(a, argparse._SubParsersAction)).choices
        opts = lambda verb: sorted(o for a in subs[verb]._actions for o in a.option_strings if o.startswith("--"))
        self.assertEqual(opts("design"), ["--allow-partial", "--ckpt", "--det", "--help", "--mode"])
        self.assertEqual(opts("warm"), ["--allow-partial", "--ckpt", "--help", "--json", "--mode"])
        self.assertEqual(set(modes.ROUTES), {"stock", "default", "exact", "fast"})

    def test_upstreams_own_switches_pass_through_the_stock_arm(self):
        """Check that mode `off` strips kit variables but keeps upstream's environment variables."""
        env = {
            "RFD3_HOIST": "1",
            "RFD3_LOW_MEMORY_MODE": "1",
            "RFD3_DENSE_SDPA_ATTENTION": "0",
            "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": "1",
            "FOUNDRY_DET_SCATTER": "1",
        }
        for extra, route in (([], "default"), (["compile_model=true"], "stock")):
            r, out = self._design(self.pristine, "off", extra=extra, env=env, python=self.stockpy, out=f"ups_{route}")
            self.assertEqual(r.returncode, 0, r.stderr)
            seen = json.load(open(os.path.join(out, "cli_seen.json")))
            self.assertEqual(
                (seen["RFD3_HOIST"], seen["RFD3_DENSE_SDPA_ATTENTION"], seen["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"]),
                (None, "0", "1"),
            )
            self.assertEqual("compile_model=true" in seen["argv"], bool(extra))
            proof = manifest.read(out)["stock_env_proof"]
            self.assertTrue(proof["ok"], proof["reasons"])
            self.assertEqual(
                (proof["forbidden_present"], proof["upstream_env"]),
                ([], {"RFD3_DENSE_SDPA_ATTENTION": "0", "RFD3_LOW_MEMORY_MODE": "1"}),
            )
            self.assertNotIn("RFD3_LOW_MEMORY_MODE", proof["forbidden_names_checked"])
            self.assertIn("FOUNDRY_DET_SCATTER", proof["forbidden_names_checked"])
            self.assertRegex(
                r.stderr,
                r"(?m)^\[rfdiffusion3-opt stock\] STOCK rc-foundry=\S+ tree=pristine python=\S+ forbidden_absent=11 upstream_env=RFD3_DENSE_SDPA_ATTENTION=0,RFD3_LOW_MEMORY_MODE=1 det=0$",
            )
            self.assertNotIn("NOT ACTIVE", r.stderr)
            self.assertNotIn("NOT STOCK", r.stderr)
            klines = [l for l in r.stderr.splitlines() if "KERNELS route=" in l]
            self.assertEqual(len(klines), 1, r.stderr)
            self.assertIn(f"KERNELS route={route} mode=off ", klines[0])
            man = manifest.read(out)
            self.assertEqual(
                (man["mode"], man["env_delta"], man["exit_code"], man["kernels"]["refused"]), ("off", {}, 0, None)
            )
        self.assertEqual(
            cli.stock_env(
                {
                    "PATH": "/bin",
                    "RFD3_DENSE_SDPA_ATTENTION": "0",
                    "RFD3_HOIST": "1",
                    "RFDIFFUSION3_OPT_DET": "1",
                    "CUBLAS_WORKSPACE_CONFIG": ":16:8",
                    "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": "1",
                }
            ),
            {
                "PATH": "/bin",
                "RFD3_DENSE_SDPA_ATTENTION": "0",
                "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": "1",
                "MODEL_OPT": registry.tree_home(),
            },
        )
        self.assertEqual(
            fx.stack.strip_env(
                {"RFD3_LOW_MEMORY_MODE": "1", "RFD3_HOIST": "1", "RFDIFFUSION3_OPT": "exact", "HOME": "/h"}
            ),
            {"RFD3_LOW_MEMORY_MODE": "1", "HOME": "/h"},
        )
        p = stock_design.env_proof(
            environ={"PATH": "/usr/bin", "RFD3_DENSE_SDPA_ATTENTION": "0", "RFD3_LOW_MEMORY_MODE": "1"}
        )
        self.assertEqual(
            (p["forbidden_present"], p["upstream_env"]),
            ([], {"RFD3_DENSE_SDPA_ATTENTION": "0", "RFD3_LOW_MEMORY_MODE": "1"}),
        )
        self.assertEqual([x for x in p["reasons"] if "environment" in x], [])
        p = stock_design.env_proof(environ={"PATH": "/usr/bin", "FOUNDRY_DET_SCATTER": "1", "RFD3_TOKEN_SDPA": "1"})
        # `env_proof` rejects `FOUNDRY_DET_SCATTER` and the kit's optimization variables.
        self.assertEqual(p["forbidden_present"], ["FOUNDRY_DET_SCATTER", "RFD3_TOKEN_SDPA"])
        self.assertIn(
            "these environment variables must be unset: FOUNDRY_DET_SCATTER, RFD3_TOKEN_SDPA", "; ".join(p["reasons"])
        )

    def test_the_checkpoint_token(self):
        fx.fake_torch(self.patched)
        for site, mode, py in ((self.pristine, "off", self.stockpy), (self.patched, "exact", None)):
            r, out = self._design(site, mode, out=f"ck_{mode}", python=py, env={"RFD3_FAKE_IMPORT_HOIST": "1"})
            self.assertEqual(r.returncode, 0, r.stderr)
            argv = json.load(open(os.path.join(out, "cli_seen.json")))["argv"]
            self.assertEqual([t for t in argv if t.startswith("ckpt_path=")], [f"ckpt_path={self.ckpt}"])
            self.assertEqual(argv[-1], f"ckpt_path={self.ckpt}")
            r, out = self._design(
                site,
                mode,
                extra=[f"ckpt_path={self.ckpt}"],
                out=f"ck_tok_{mode}",
                python=py,
                env={"RFD3_FAKE_IMPORT_HOIST": "1"},
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(
                [t for t in json.load(open(os.path.join(out, "cli_seen.json")))["argv"] if t.startswith("ckpt_path=")],
                [f"ckpt_path={self.ckpt}"],
            )
            r, out = self._design(site, mode, extra=["ckpt_path=/elsewhere.ckpt"], out=f"ck_clash_{mode}", python=py)
            self.assertEqual(r.returncode, cli.EXIT_USAGE, r.stderr)
            self.assertIn(f"design: --ckpt {self.ckpt} and ckpt_path=/elsewhere.ckpt are different paths", r.stderr)
            self.assertFalse(os.path.isdir(out))
        r = fx.run_cli(
            ["design", "--mode", "off", f"inputs={self.spec}", f"out_dir={os.path.join(self.td.name, 'nock')}"],
            self.pristine,
            bin_dir=self.bin,
            python=self.stockpy,
        )
        self.assertEqual(r.returncode, cli.EXIT_USAGE, r.stderr)
        self.assertIn("design: no checkpoint given. Set RFD3_CKPT, or pass --ckpt FILE or ckpt_path=FILE", r.stderr)

    def test_settings_after_a_double_dash_reach_upstream(self):
        fx.fake_torch(self.patched)
        for site, mode, py in ((self.pristine, "off", self.stockpy), (self.patched, "exact", None)):
            out = os.path.join(self.td.name, f"dash_{mode}")
            r = fx.run_cli(
                [
                    "design", "--mode", mode, f"inputs={self.spec}", f"out_dir={out}", "--ckpt", self.ckpt,
                    "--", "diffusion_batch_size=2",
                ],
                site,
                bin_dir=self.bin,
                python=py,
                env={"RFD3_FAKE_IMPORT_HOIST": "1"},
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(
                json.load(open(os.path.join(out, "cli_seen.json")))["argv"][1:],
                [f"inputs={self.spec}", f"out_dir={out}", "diffusion_batch_size=2", f"ckpt_path={self.ckpt}"],
            )

    def test_off_route_refuses_a_patched_interpreter(self):
        patchedpy = fx.make_venv(os.path.join(self.td.name, "pv"), self.patched)
        r, out = self._design(self.patched, "off", python=patchedpy)
        self.assertEqual(r.returncode, 3)
        self.assertIn("NOT STOCK", r.stderr)
        self.assertIn("RFdiffusion3 has been patched or modified", r.stderr)
        self.assertFalse(os.path.exists(os.path.join(out, "cli_seen.json")))
        proof = manifest.read(out)["stock_env_proof"]
        self.assertFalse(proof["ok"])

    def test_off_route_uses_the_named_stock_interpreter(self):
        """Check that `--mode off` uses RFDIFFUSION3_STOCK_PYTHON in isolated mode (-I)."""
        r, out = self._design(self.patched, "off", env={"RFDIFFUSION3_STOCK_PYTHON": self.stockpy})
        self.assertEqual(r.returncode, 0, r.stderr)
        proof = manifest.read(out)["stock_env_proof"]
        self.assertTrue(proof["ok"], proof)
        self.assertEqual(os.path.realpath(proof["python"]), os.path.realpath(self.stockpy))
        self.assertIn(f"stock interpreter={self.stockpy}", r.stderr)

    def test_exact_route_in_process(self):
        fx.fake_torch(self.patched)
        r, out = self._design(
            self.patched,
            "exact",
            extra=["--", "inference_sampler.step_scale=3.0", "seed=5", "dump_trajectories=True"],
            env={"RFD3_FAKE_IMPORT_HOIST": "1"},
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        seen = json.load(open(os.path.join(out, "cli_seen.json")))
        self.assertEqual(seen["RFD3_HOIST"], "1")
        self.assertIn("[rfdiffusion3-opt] APPLIED rfd3.model.hoist RFD3_HOIST=True", r.stderr)
        self.assertIn("diffusion_batch_size=2", seen["argv"])
        self.assertIn("inference_sampler.step_scale=3.0", seen["argv"])
        self.assertIn("seed=5", seen["argv"])
        self.assertEqual(seen["argv"][-2:], ["dump_trajectories=True", f"ckpt_path={self.ckpt}"])
        self.assertIn(
            "ACTIVE mode=exact env=RFD3_HOIST=1,RFD3_FZT=1,RFD3_CUDAGRAPH=1,RFD3_INIT_CHUNK=1 "
            "interpreter=patched(10/10 patched)",
            r.stderr,
        )
        self.assertRegex(r.stderr, r" applied=at-import attn_pin=1 alloc_conf=\S+ det=0 trigger=design")
        self.assertIn(
            f"design mode=exact det=0 command=rfd3 design inputs={self.spec} out_dir={out} diffusion_batch_size=2 "
            f"inference_sampler.step_scale=3.0 seed=5 dump_trajectories=True ckpt_path={self.ckpt}",
            r.stderr,
        )
        self.assertIn("[rfdiffusion3-opt] EXIT pid=", r.stderr)
        man = manifest.read(out)
        self.assertEqual(man["mode"], "exact")
        self.assertTrue(man["active"])
        self.assertEqual(
            man["env_delta"], {"RFD3_HOIST": "1", "RFD3_FZT": "1", "RFD3_CUDAGRAPH": "1", "RFD3_INIT_CHUNK": "1"}
        )
        self.assertEqual(
            man["settings"]["values"],
            {
                "diffusion_batch_size": "2",
                "inference_sampler.step_scale": "3.0",
                "seed": "5",
                "dump_trajectories": "True",
            },
        )
        self.assertEqual(man["interpreter"]["states"]["rfd3/model/hoist.py"], "patched")
        self.assertEqual((man["spec"]["value"], man["spec"]["is_file"]), (self.spec, True))
        self.assertTrue(all("sha256" in o for o in man["outputs"]), man["outputs"])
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
        self.assertEqual(
            man["activation_report"]["levers_planned"], ["RFD3_CUDAGRAPH", "RFD3_FZT", "RFD3_HOIST", "RFD3_INIT_CHUNK"]
        )
        self.assertEqual(
            (man["activation_report"]["det"], man["activation_report"].get("declined")), ({"level": 0}, None)
        )
        self.assertEqual(man["exit_code"], 0)

    def test_kit_modes_attempt_any_batch(self):
        fx.fake_torch(self.patched)
        spec = os.path.join(self.td.name, "L500.json")
        json.dump({"L500_000": {"dialect": 2, "length": "500"}}, open(spec, "w"))
        for mode in ("exact", "fast"):
            out = os.path.join(self.td.name, f"big_{mode}")
            r = fx.run_cli(
                [
                    "design", "--mode", mode, "--ckpt", self.ckpt, f"inputs={spec}", f"out_dir={out}",
                    "diffusion_batch_size=512",
                ],
                self.patched,
                bin_dir=self.bin,
                env={"RFD3_FAKE_IMPORT_HOIST": "1"},
            )
            self.assertIn(f"[rfdiffusion3-opt] ACTIVE mode={mode} ", r.stderr, r.stderr)
            seen = json.load(open(os.path.join(out, "cli_seen.json")))
            self.assertIn("diffusion_batch_size=512", seen["argv"])

    def test_exact_route_refused_on_pristine(self):
        r, out = self._design(self.pristine, "exact")
        self.assertEqual(r.returncode, 3)
        self.assertIn("NOT ACTIVE: the kit's patches are missing", r.stderr)
        self.assertFalse(os.path.exists(os.path.join(out, "cli_seen.json")))

    def test_mode_argument_precedence_and_usage(self):
        fx.fake_torch(self.patched)
        r, out = self._design(self.patched, "exact", env={"RFDIFFUSION3_OPT": "off", "RFD3_FAKE_IMPORT_HOIST": "1"})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("ACTIVE mode=exact env=RFD3_HOIST=1", r.stderr)
        self.assertEqual(manifest.read(out)["mode"], "exact")
        r, _ = self._design(self.patched, "other")
        self.assertEqual(r.returncode, 2)
        self.assertIn("invalid choice: 'other'", r.stderr)
        r = fx.run_cli(
            ["design", "--mode", "exact", f"inputs={self.spec}", f"out_dir={os.path.join(self.td.name, 'o')}"],
            self.patched,
            bin_dir=self.bin,
        )
        self.assertEqual(r.returncode, 2)
        self.assertIn("--ckpt", r.stderr)
        r = fx.run_cli(
            [
                "design", "--mode", "exact", "--det", "2", "--ckpt", self.ckpt, f"inputs={self.spec}",
                f"out_dir={os.path.join(self.td.name, 'o')}",
            ],
            self.patched,
            bin_dir=self.bin,
        )
        self.assertEqual(r.returncode, 2)
        self.assertRegex(r.stderr, "--det: invalid choice: '?2")
        r = fx.run_cli([], self.patched)
        self.assertEqual(r.returncode, 2)
        r = fx.run_cli(["--version"], self.patched)
        self.assertEqual(r.returncode, 2)

    def test_inputs_is_upstreams_value_verbatim(self):
        fx.fake_torch(self.patched)
        for site, mode, py in ((self.patched, "exact", None), (self.pristine, "off", self.stockpy)):
            out = os.path.join(self.td.name, f"verbatim_{mode}")
            r = fx.run_cli(
                ["design", "--mode", mode, "--ckpt", self.ckpt, "inputs=A11-20,/0,B5-9", f"out_dir={out}"],
                site,
                bin_dir=self.bin,
                python=py,
                env={"RFD3_FAKE_IMPORT_HOIST": "1"},
            )
            self.assertNotEqual(r.returncode, cli.EXIT_USAGE, r.stderr)
            self.assertNotIn("not found", r.stderr.split("Traceback")[0])
            self.assertIn(
                f"-- design inputs=A11-20,/0,B5-9 out_dir={out} ckpt_path={self.ckpt}"
                if mode == "off"
                else f"command=rfd3 design inputs=A11-20,/0,B5-9 out_dir={out} ckpt_path={self.ckpt}",
                r.stderr,
            )
            self.assertEqual(r.returncode, cli.EXIT_FAIL, r.stderr)
        rel = os.path.relpath(self.spec)
        r = fx.run_cli(
            [
                "design", "--mode", "off", "--ckpt", self.ckpt, f"inputs={rel}",
                f"out_dir={os.path.join(self.td.name, 'abs')}", "--", "diffusion_batch_size=1",
            ],
            self.pristine,
            bin_dir=self.bin,
            python=self.stockpy,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn(f"inputs={rel} ", r.stderr)

    def test_check_exit_codes(self):
        r = fx.run_cli(["check"], self.patched, bin_dir=self.bin)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn(
            f"DRY-RUN mode={modes.DEFAULT_MODE} env={modes.describe_env(modes.resolve(None).env)} "
            "interpreter=patched(10/10 patched)",
            r.stderr,
        )
        r = fx.run_cli(["check", "--mode", "exact"], self.patched, bin_dir=self.bin)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn(
            "DRY-RUN mode=exact env=RFD3_HOIST=1,RFD3_FZT=1,RFD3_CUDAGRAPH=1,RFD3_INIT_CHUNK=1 "
            "interpreter=patched(10/10 patched)",
            r.stderr,
        )
        self.assertIn("applied=dry-run", r.stderr)
        r = fx.run_cli(["check", "--mode", "exact", "--json"], self.pristine, bin_dir=self.bin)
        self.assertEqual(r.returncode, 3)
        rep = json.loads(r.stdout)
        self.assertFalse(rep["active"])
        self.assertTrue(any("the kit's patches are missing" in f for f in rep["findings"]))
        self.assertIn("would_refuse=", r.stderr)
        r = fx.run_cli(["check", "--mode", "off"], self.pristine, bin_dir=self.bin)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn(f"mode off: found an unpatched RFdiffusion3 for {sys.executable}.\n", r.stderr)
        r = fx.run_cli(["check", "--mode", "off"], self.patched, bin_dir=self.bin)
        self.assertEqual(r.returncode, 3)
        r = fx.run_cli(
            ["check", "--mode", "off"], self.patched, env={"RFDIFFUSION3_STOCK_PYTHON": self.stockpy}, bin_dir=self.bin
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn(f"mode off: found an unpatched RFdiffusion3 for {self.stockpy}", r.stderr)
        self.assertNotIn("couldn't find an unpatched", r.stderr)
        # A pristine tree passes even if its distribution doesn't match the pin.
        unpinned = fx.unpin_distribution(fx.make_site(os.path.join(self.td.name, "u"), "pristine"))
        r = fx.run_cli(["check", "--mode", "off"], unpinned, bin_dir=self.bin)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("Details: rc-foundry 0.2.1.dev13+g4010e3e2e was installed from an unrecognized source", r.stderr)
        self.assertEqual(
            len([l for l in r.stderr.splitlines() if l.startswith("[rfdiffusion3-opt] PINS ")]), 1, r.stderr
        )
        r = fx.run_cli(
            ["check", "--mode", "exact"],
            fx.unpin_distribution(fx.make_site(os.path.join(self.td.name, "up"), "patched")),
            bin_dir=self.bin,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("] PINS rc-foundry ", r.stderr)
        self.assertNotIn("would_refuse", r.stderr)
        r = fx.run_cli(["check", "--mode", "fast"], self.patched, bin_dir=self.bin)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn(
            "DRY-RUN mode=fast "
            "env=RFD3_HOIST=1,RFD3_FZT=1,RFD3_CUDAGRAPH=1,RFD3_INIT_CHUNK=1,RFD3_COMPILE=1,RFD3_TOKEN_SDPA=1,RFD3_GATHER_ATTN=1",
            r.stderr,
        )
        r = fx.run_cli(["check", "--mode", "other"], self.patched, bin_dir=self.bin)
        self.assertEqual(r.returncode, 2)
        r = fx.run_cli(["check"], self.patched, env={"RFDIFFUSION3_OPT": "exact"}, bin_dir=self.bin)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_warm_child_reports_after_initialize(self):
        """Check that the warm-up child reports after `engine.initialize()` loads the kit module."""
        from .. import warm

        self.assertLess(warm.CHILD.index("engine.initialize()"), warm.CHILD.index("stack.report_applied()"))
        self.assertLess(warm.CHILD.index("rfdiffusion3_opt.enable(mode"), warm.CHILD.index("from rfd3.engine import"))

    def test_warm_without_checkpoint(self):
        r = fx.run_cli(["warm", "--mode", "exact"], self.patched, bin_dir=self.bin)
        self.assertEqual(r.returncode, 2)
        self.assertIn("WARM FAIL", r.stderr)
        self.assertIn("checkpoint not found", r.stderr)

    def test_warm_not_active_on_pristine(self):
        r = fx.run_cli(["warm", "--mode", "exact", "--ckpt", self.ckpt], self.pristine, bin_dir=self.bin)
        self.assertEqual(r.returncode, 3)
        self.assertIn("WARM FAIL", r.stderr)
        self.assertIn("error=NotActive", r.stderr)
        self.assertIn("the kit's patches are missing", r.stderr)

    def test_warm_off_is_proven_stock(self):
        from .. import warm

        fx.stub_engine(self.pristine)
        seen = os.path.join(self.td.name, "warm_seen.json")
        r = fx.run_cli(
            ["warm", "--mode", "off", "--ckpt", self.ckpt, "--json"],
            self.pristine,
            env={"RFD3_HOIST": "1", "RFD3_LOW_MEMORY_MODE": "1", "RFD3_FAKE_SEEN": seen},
            bin_dir=self.bin,
            python=self.stockpy,
        )
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        self.assertIn("WARM PASS mode=off", r.stderr)
        res = json.loads(r.stdout)
        self.assertTrue(os.path.isfile(res["log"]), res)
        self.assertTrue(
            res["stock_proof"].startswith(
                "[rfdiffusion3-opt stock] STOCK rc-foundry=0.2.1.dev13+g4010e3e2e tree=pristine"
            ),
            res["stock_proof"],
        )
        self.assertTrue(
            res["stock_proof"].endswith(" forbidden_absent=11 upstream_env=RFD3_LOW_MEMORY_MODE=1 det=0"),
            res["stock_proof"],
        )
        self.assertTrue(res["applied"].startswith("[rfdiffusion3-opt] APPLIED none"))
        self.assertTrue(
            res["activation"].startswith("[rfdiffusion3-opt] NOT ACTIVE mode=off env=none interpreter=pristine(")
        )
        self.assertIn(
            "env_present=RFD3_LOW_MEMORY_MODE (--mode off ignores the kit's variables, but not RFdiffusion3's own)",
            res["activation"],
        )
        text = open(res["log"]).read()
        self.assertLess(text.index("] STOCK "), text.index("] APPLIED none"))
        d = json.load(open(seen))
        self.assertIsNone(d["RFD3_HOIST"])
        self.assertIsNone(d["RFDIFFUSION3_OPT"])
        self.assertFalse(d["hoist_imported"])
        self.assertEqual(os.path.realpath(d["python"]), os.path.realpath(self.stockpy))
        from unittest import mock

        with mock.patch.dict(
            os.environ,
            {
                "RFD3_HOIST": "1",
                "RFDIFFUSION3_OPT_DET": "1",
                "RFD3_LOW_MEMORY_MODE": "1",
                "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": "1",
            },
        ):
            env = warm.child_env("off")
        self.assertTrue(
            all(n not in env for n in list(fx.stack.lever_names()) + list(fx.stack.PACKAGE_ENV)), sorted(env)
        )
        self.assertEqual((env["RFD3_LOW_MEMORY_MODE"], env["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"]), ("1", "1"))

    def test_warm_off_refuses_a_non_stock_interpreter(self):
        fx.stub_engine(self.patched)
        patchedpy = fx.make_venv(os.path.join(self.td.name, "pv"), self.patched)
        seen = os.path.join(self.td.name, "warm_seen.json")
        r = fx.run_cli(
            ["warm", "--mode", "off", "--ckpt", self.ckpt, "--json"],
            self.patched,
            env={"RFD3_HOIST": "1", "RFD3_FAKE_SEEN": seen},
            bin_dir=self.bin,
            python=patchedpy,
        )
        self.assertEqual(r.returncode, 3, r.stderr)
        self.assertIn("WARM FAIL mode=off", r.stderr)
        self.assertIn("error=NotStock", r.stderr)
        self.assertIn("RFdiffusion3 has been patched or modified", r.stderr)
        self.assertFalse(os.path.exists(seen))
        res = json.loads(r.stdout)
        self.assertTrue(res["stock_proof"].startswith("[rfdiffusion3-opt stock] NOT STOCK"))
        self.assertIsNone(res["applied"])

    def test_checkpoint_digest_cache(self):
        from unittest import mock

        with mock.patch.dict(os.environ, {manifest.CACHE_ENV: os.path.join(self.td.name, "cache")}):
            sha, src = manifest.checkpoint_sha256(self.ckpt)
            self.assertEqual((sha, src), (registry.sha256_of(self.ckpt), "hashed"))
            self.assertEqual(manifest.checkpoint_sha256(self.ckpt), (sha, "cache"))
            with open(self.ckpt, "ab") as fh:
                fh.write(b"!")
            sha2, src2 = manifest.checkpoint_sha256(self.ckpt)
            self.assertEqual((sha2 == registry.sha256_of(self.ckpt), sha2 != sha, src2), (True, True, "hashed"))
            self.assertTrue(os.path.isfile(manifest.digest_cache_path()))


class TestStockProof(unittest.TestCase):
    def test_env_proof_names_every_failure(self):
        with tempfile.TemporaryDirectory() as td:
            site = fx.make_site(td, "pristine")
            code = '''
import json, os, sys
os.environ["MODEL_OPT"] = os.environ["MODEL_OPT"]
from rfdiffusion3_opt import stock_design
p = stock_design.env_proof(dict(os.environ, RFD3_CUDAGRAPH="1", RFD3_LOW_MEMORY_MODE="1"))
q = stock_design.env_proof(dict(os.environ, RFD3_LOW_MEMORY_MODE="1"))
print(json.dumps({"ok": p["ok"], "present": p["forbidden_present"], "reasons": p["reasons"], "n": len(p["forbidden_names_checked"]), "ups": p["upstream_env"], "notes": p["pins"]["notes"],
                  "q_ok": q["ok"], "q_line": stock_design.stock_line(q), "q_pins": stock_design.pins_note_lines(q)}))
'''
            r = fx.run_py(code, site)
            d = json.loads(r.stdout.strip().splitlines()[-1])
            self.assertFalse(d["ok"])
            self.assertEqual(d["present"], ["RFD3_CUDAGRAPH"])
            self.assertEqual(d["reasons"], ["these environment variables must be unset: RFD3_CUDAGRAPH"])
            self.assertEqual((d["n"], d["ups"], d["notes"]), (11, {"RFD3_LOW_MEMORY_MODE": "1"}, []))
            self.assertTrue(d["q_ok"])
            self.assertEqual(d["q_pins"], [])
            self.assertRegex(
                d["q_line"],
                r"^\[rfdiffusion3-opt stock\] STOCK rc-foundry=0\.2\.1\.dev13\+g4010e3e2e tree=pristine python=\S+ forbidden_absent=11 upstream_env=RFD3_LOW_MEMORY_MODE=1 det=0$",
            )
            sitedir = os.path.join(td, "sitedir")
            os.makedirs(sitedir)
            with open(os.path.join(sitedir, "rfdiffusion3_opt_autoload.pth"), "w") as f:
                f.write(open(os.path.join(fx.PKG_PARENT, "rfdiffusion3_opt_autoload.pth")).read())
            r = fx.run_py(
                f"import site; site.addsitedir({sitedir!r})\n"
                "import json,os\n"
                "from rfdiffusion3_opt import stock_design\n"
                "p=stock_design.env_proof()\n"
                "print(json.dumps({'ok': p['ok'], 'r': p['reasons']}))",
                site,
                env={"RFDIFFUSION3_OPT": "exact"},
            )
            d = json.loads(r.stdout.strip().splitlines()[-1])
            self.assertFalse(d["ok"])
            self.assertTrue(any("a mode was already selected" in x for x in d["r"]), d)

    def test_the_tree_is_the_gate_the_pin_a_note(self):
        with tempfile.TemporaryDirectory() as td:
            probe = (
                "import json, os\n"
                "from rfdiffusion3_opt import stock_design\n"
                "p = stock_design.env_proof()\n"
                "print(json.dumps({'ok': p['ok'], 'reasons': p['reasons'], 'notes': p['pins']['notes'], 'lines': "
                "stock_design.pins_note_lines(p), 'pristine': p['pins']['pristine']}))"
            )
            d = json.loads(
                fx.run_py(probe, fx.unpin_distribution(fx.make_site(os.path.join(td, "u"), "pristine")))
                .stdout.strip()
                .splitlines()[-1]
            )
            self.assertEqual((d["ok"], d["reasons"], d["pristine"]), (True, [], True))
            self.assertEqual(len(d["notes"]), 1)
            self.assertIn(
                "rc-foundry 0.2.1.dev13+g4010e3e2e was installed from an unrecognized source. Expected version",
                d["notes"][0],
            )
            self.assertEqual(d["lines"], [f"[rfdiffusion3-opt stock] PINS {d['notes'][0]}"])
            d = json.loads(
                fx.run_py(probe, fx.make_site(os.path.join(td, "p"), "patched")).stdout.strip().splitlines()[-1]
            )
            self.assertEqual((d["ok"], d["pristine"]), (False, False))
            self.assertEqual(len(d["reasons"]), 1)
            self.assertTrue(
                d["reasons"][0].startswith("RFdiffusion3 has been patched or modified: rfd3/model/"), d["reasons"]
            )
            self.assertTrue(
                all(n.startswith("RFdiffusion3 has been patched or modified: ") for n in d["notes"]), d["notes"]
            )
            r = fx.run_py(
                "import sys\n"
                "from rfdiffusion3_opt import stock_design\n"
                "sys.exit(stock_design.main(['--det', '0', '--', 'design', 'out_dir=/nonexistent/o']))",
                fx.make_site(os.path.join(td, "p2"), "patched"),
            )
            self.assertEqual(r.returncode, stock_design.EXIT_NOT_STOCK, r.stderr)
            self.assertRegex(
                r.stderr, r"(?m)^\[rfdiffusion3-opt stock\] NOT STOCK: RFdiffusion3 has been patched or modified: "
            )

    def test_usage(self):
        self.assertEqual(stock_design.main(["--", "check"]), 2)
        self.assertEqual(stock_design.main([]), 2)


if __name__ == "__main__":
    unittest.main()
