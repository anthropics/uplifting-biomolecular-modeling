"""Test that out-of-memory errors propagate through fallback handlers."""

import ast
import os
import unittest

from opt_core.oom import is_oom

from boltzgen_opt import modes, stack

from . import _stubs

HOME = stack.opt_home()
PKG = os.path.dirname(os.path.abspath(stack.__file__))

# (re-raises OOM first, reason) for each broad except handler.
PACKAGE_HANDLERS = {
    "_autoload.py": [
        (False, "OTHER probe of the other finders on sys.meta_path"),
        (False, "OTHER named refusal inside site (exit 3); a raise there is swallowed by site.py"),
    ],
    "census.py": [
        (False, "OTHER census hook: probe of the other finders on sys.meta_path"),
        (
            True,
            (
                "REROUTE census install: a library that fails to import is the `absent` word (a finding of the run's "
                "record; a kit mode's child refuses on it before the step) — OOM re-raised first"
            ),
        ),
        (False, "OTHER census: distribution-name probe for the ops build tag"),
        (False, "OTHER census: the library's capability-flag probe"),
        (False, "OTHER census: device capability probe"),
        (False, "OTHER census: autocast dtype probe while naming a reference call's rule"),
        (
            False,
            (
                "OTHER census: naming a reference call's rule from shapes (no allocation); an unparsed "
                "shape is named, not guessed"
            ),
        ),
        (False, "OTHER census: metadata copy onto the pass-through wrapper"),
        (False, "OTHER census: the library's forward-backend name for a served call (shape predicates, no allocation)"),
        (False, "OTHER census: metadata copy onto the pass-through wrapper"),
        (False, "OTHER census: shape read for a word"),
        (False, "OTHER census: metadata copy onto the observer wrapper"),
        (False, "OTHER census stack words: TF32-flag read at a call"),
        (False, "OTHER census stack words: TorchDynamo counter read (named `unknown:` on failure)"),
        (False, "OTHER census stack words: one fact probe (named `unknown:` on failure)"),
        (False, "OTHER census PEAK line: allocator-maxima reset probe (no device / no context: nothing to reset)"),
        (
            False,
            "OTHER census PEAK line: allocator-maxima read (report-only; a process without CUDA prints no PEAK line)",
        ),
        (False, "OTHER census: the exit line never prints nothing — a census that cannot format itself says so"),
    ],
    "stack.py": [
        (False, "OTHER package metadata probe"),
        (False, "OTHER nvidia-smi probe"),
        (False, "OTHER nvidia-smi parse"),
        (False, "OTHER torch version.py parse"),
        (False, "OTHER import probe before arming the instance counter"),
        (True, "REROUTE kit-import loop of activate(): a failed install is a NOT ACTIVE report — OOM re-raised first"),
        (
            True,
            (
                "REROUTE exit verdict: a kit module's gate() that raises is itself the finding (the lever counts as "
                "fallen back) — OOM re-raised first"
            ),
        ),
        (
            True,
            (
                "REROUTE step gate: upstream's task class not importable in this process (no model step can run "
                "here) — OOM re-raised first"
            ),
        ),
        (
            False,
            (
                "OTHER exit verdict at interpreter exit: a verdict that raised is a named refusal (exit 3), never a "
                "pass — nothing is left to re-raise into"
            ),
        ),
    ],
    "weights.py": [
        (False, "OTHER install --weights: the downloader import, named"),
        (
            False,
            (
                "OTHER install --weights: upstream's transfer error relayed by name (CPU step, "
                "nothing of the model is loaded)"
            ),
        ),
    ],
}
SERVED_CARRIED_DIRS = [stack.kit_src(k)[len(HOME) + 1 :] for k in modes.KITS]
CARRIED_HANDLERS = {
    "forward/step_runner/src/xa_fastinit.py": [
        (False, "OTHER num_workers probe (unserved_reason: a probe error is itself the reason the lever cannot serve)"),
        (False, "OTHER coverage proof over parameter names and shapes (no allocation) -> replay of the stock inits"),
        (False, "OTHER install: attribute re-point"),
    ],
    "forward/step_runner/src/xa_hoist.py": [
        (False, "OTHER tensor version attribute probe"),
        (True, "REROUTE mask build/refresh (allocates) -> lever disabled, stock masks"),
        (True, "REROUTE mask build inside the wrapped DiffusionModule.forward (allocates) -> lever disabled"),
        (True, "REROUTE mask refresh after a graph bind (allocates) -> lever disabled"),
        (False, "OTHER install: attribute re-points"),
    ],
    "forward/step_runner/src/xa_run.py": [(False, "OTHER cleanup between steps")],
    "forward/fast_inference/src/bg_graph_patch.py": [
        (True, "REROUTE CUDA-graph capture (allocates the pool) -> predraw mode")
    ],
    "forward/fast_levers/src/fl_levers.py": [
        (
            True,
            (
                "REROUTE dit_fused: the fused DiT layer call (_layer_fused, allocates) -> the lever disabled by "
                "name, the unfused statements serve (partial run)"
            ),
        ),
        (
            True,
            (
                "REROUTE attn_bf16: the bf16 attention call (allocates casts, the aligned mask buffer, the kernel's "
                "workspace) -> the lever disabled by name, the stock fp32 call serves"
            ),
        ),
        (
            True,
            (
                "REROUTE dit_fused: the kernel import probe (no triton / no CUDA toolchain) -> off by "
                "name, OOM re-raised first"
            ),
        ),
        (False, "OTHER census: the exit lines never print nothing — a census that cannot format itself says so"),
    ],
    "forward/fast_inference/src/bg_hook.py": [
        (False, "OTHER telemetry flush"),
        (False, "OTHER kernel call counters: import + re-point"),
        (False, "OTHER cuda synchronize for timing"),
        (False, "OTHER memory telemetry"),
        (False, "OTHER telemetry: graph stats read"),
        (False, "OTHER per-step telemetry record"),
        (
            False,
            (
                "OTHER hook install at import (imports, re-points, the numpy-stream seed fix): a failure leaves "
                "seed_fix unproven -> the census names it, exit 3"
            ),
        ),
    ],
    "forward/fast_inference/src/bg_inproc.py": [
        (False, "OTHER cleanup: autocast cache"),
        (False, "OTHER cleanup: graph release"),
    ],
    "forward/fast_inference/src/sitecustomize.py": [
        (
            False,
            (
                "OTHER interpreter-start hook loader: site.py swallows a raise here; activation "
                "refuses by name without bg_hook"
            ),
        )
    ],
    "host/writer_levers/src/hl_levers.py": [
        (False, "OTHER writer-process priority probe (os.nice)"),
        (False, "OTHER writer-process thread-count probe"),
        (
            False,
            "OTHER design-count read for the tally (a shape attribute of a tensor already on the host; no allocation)",
        ),
        (
            False,
            (
                "OTHER drain at the predict loop's end: the census of the failed write printed, then the failure "
                "re-raised by name — nothing continues without the lever"
            ),
        ),
        (
            False,
            (
                "OTHER drain at interpreter exit after a loop that ended mid-way: the failure is logged into the "
                "tally and the GATE-FAIL line; the core's guard sets the exit status"
            ),
        ),
        (False, "OTHER census: the exit report never masks the process's own status"),
    ],
}


def broad_handlers(path):
    """Return whether each broad except handler in a module re-raises OOM first, in line order."""
    with open(path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ExceptHandler):
            continue
        if node.type is None:
            broad = True
        else:
            elts = node.type.elts if isinstance(node.type, ast.Tuple) else [node.type]
            names = [(e.attr if isinstance(e, ast.Attribute) else getattr(e, "id", None)) for e in elts]
            broad = any(n in ("Exception", "BaseException") for n in names) or (
                isinstance(node.type, ast.Tuple) and "RuntimeError" in names
            )
        if not broad:
            continue
        first = node.body[0]
        reraise = (
            isinstance(first, ast.If)
            and isinstance(first.test, ast.Call)
            and getattr(first.test.func, "id", None) == "is_oom"
            and [type(s) for s in first.body] == [ast.Raise]
            and first.body[0].exc is None
        )
        out.append((node.lineno, reraise))
    return [reraise for _, reraise in sorted(out)]


class TestOomPropagates(unittest.TestCase):
    def test_the_classifier_is_the_cores_one(self):
        self.assertIs(stack.is_oom, is_oom)
        self.assertEqual(is_oom.__module__, "opt_core.oom")

    def test_enable_raises_an_oom_from_a_kit_install_instead_of_reporting_not_active(self):
        site = _stubs.materialize(self._tmp())
        code = r"""
import importlib, json, sys
import torch
import boltzgen_opt
from boltzgen_opt import stack
OOM = getattr(torch.cuda, "OutOfMemoryError", None) or torch.OutOfMemoryError
KIND, STRICT = sys.argv[1], sys.argv[2] == "strict"
real = importlib.import_module
def raising(name, *a, **k):
    if name == "sz_levers":
        raise (OOM("CUDA out of memory (mock)") if KIND == "oom" else RuntimeError("mock install failure"))
    return real(name, *a, **k)
stack.importlib.import_module = raising
try:
    rep = boltzgen_opt.enable("big", strict=STRICT)
    rec = {"returned": True, "active": rep["active"], "reason": rep.get("reason")}
except BaseException as e:
    rec = {"returned": False, "exc": type(e).__name__, "is_oom": __import__("opt_core.oom", fromlist=["is_oom"]).is_oom(e), "msg": str(e)[:120]}
print("RECORD " + json.dumps(rec))
"""
        for kind in ("oom", "other"):
            # Use a fresh interpreter per case, since activation leaves kit modules loaded.
            for strict in ("strict", "lenient"):
                rc, out, err = _stubs.run_py(code, _stubs.clean_env(site), args=[kind, strict])
                self.assertEqual(rc, 0, err[-2000:])
                rec = next(__import__("json").loads(ln[7:]) for ln in out.splitlines() if ln.startswith("RECORD "))
                if kind == "oom":
                    self.assertEqual(
                        (rec["returned"], rec["exc"], rec["is_oom"]), (False, "OutOfMemoryError", True), (strict, rec)
                    )
                    self.assertNotIn("NOT ACTIVE", err)
                elif strict == "lenient":
                    self.assertEqual((rec["returned"], rec["active"]), (True, False), rec)
                    self.assertTrue(
                        rec["reason"].startswith(
                            "failed to import kit module 'sz_levers' (after importing ['bg_hook', 'xa_fastinit', "
                            "'xa_hoist']): RuntimeError('mock install failure')"
                        ),
                        rec,
                    )
                else:
                    self.assertEqual(
                        (rec["returned"], rec["exc"], rec["is_oom"]), (False, "ActivationError", False), rec
                    )

    def test_a_carried_levers_fallback_reraises_an_oom_through_the_activated_model_call(self):
        site = _stubs.materialize(self._tmp())
        code = r"""
import json, sys
import torch
import boltzgen_opt
OOM = getattr(torch.cuda, "OutOfMemoryError", None) or torch.OutOfMemoryError
KIND = sys.argv[1]
rep = boltzgen_opt.enable("exact", strict=True)
import xa_hoist
from boltzgen.model.modules.diffusion import DiffusionModule
assert getattr(DiffusionModule.forward, "_xa_hoist", False), "the hoist is installed on the stub DiffusionModule"
def raising(*a, **k):
    raise (OOM("CUDA out of memory (mock)") if KIND == "oom" else RuntimeError("mock mask build failure"))
xa_hoist._get_entry = raising
m = DiffusionModule().eval()
rec = {"active": rep["active"], "enabled_before": xa_hoist.STATS["enabled"]}
try:
    with torch.no_grad():
        out = m(None, None, None, None, {}, {}, 1)
    rec.update(returned=True, out=repr(out))
except BaseException as e:
    rec.update(returned=False, exc=type(e).__name__, is_oom=__import__("opt_core.oom", fromlist=["is_oom"]).is_oom(e))
rec["enabled_after"] = xa_hoist.STATS["enabled"]
print("RECORD " + json.dumps(rec))
"""
        for kind in ("oom", "other"):
            rc, out, err = _stubs.run_py(code, _stubs.clean_env(site), args=[kind])
            self.assertEqual(rc, 0, err[-2000:])
            rec = next(__import__("json").loads(ln[7:]) for ln in out.splitlines() if ln.startswith("RECORD "))
            self.assertEqual((rec["active"], rec["enabled_before"]), (True, True), rec)
            if kind == "oom":
                self.assertEqual(
                    (rec["returned"], rec["exc"], rec["is_oom"], rec["enabled_after"]),
                    (False, "OutOfMemoryError", True, True),
                    rec,
                )
                self.assertNotIn("[xa_hoist] DISABLED", err)
            else:
                self.assertEqual((rec["returned"], rec["out"], rec["enabled_after"]), (True, "None", False), rec)
                self.assertIn("[xa_hoist] DISABLED: build failed: RuntimeError('mock mask build failure')", err)

    def test_every_broad_handler_on_a_served_path_is_accounted(self):
        have = {f: broad_handlers(os.path.join(PKG, f)) for f in sorted(os.listdir(PKG)) if f.endswith(".py")}
        have = {f: v for f, v in have.items() if v}
        self.assertEqual(have, {f: [rr for rr, _ in rows] for f, rows in PACKAGE_HANDLERS.items()})
        have = {}
        for d in SERVED_CARRIED_DIRS:
            for f in sorted(os.listdir(os.path.join(HOME, d))):
                if f.endswith(".py"):
                    rows = broad_handlers(os.path.join(HOME, d, f))
                    if rows:
                        have[f"{d}/{f}"] = rows
        self.assertEqual(have, {f: [rr for rr, _ in rows] for f, rows in CARRIED_HANDLERS.items()})
        for table in (PACKAGE_HANDLERS, CARRIED_HANDLERS):
            for f, rows in table.items():
                for rr, why in rows:
                    self.assertTrue(why.startswith(("REROUTE ", "OTHER ")), (f, why))
                    if why.startswith("OTHER "):
                        self.assertFalse(rr, (f, why))

    def test_the_levers_catch_no_broad_exception_but_the_named_ones(self):
        self.assertEqual(broad_handlers(os.path.join(stack.kit_src(modes.KIT_SIZE_LEVERS), "sz_levers.py")), [])
        self.assertEqual(
            broad_handlers(os.path.join(stack.kit_src(modes.KIT_FAST_LEVERS), "fl_levers.py")),
            [rr for rr, _ in CARRIED_HANDLERS["forward/fast_levers/src/fl_levers.py"]],
        )
        hl = broad_handlers(os.path.join(stack.kit_src(modes.KIT_HOST_LEVERS), "hl_levers.py"))
        self.assertEqual(hl, [rr for rr, _ in CARRIED_HANDLERS["host/writer_levers/src/hl_levers.py"]])
        self.assertFalse(any(hl))

    def _tmp(self):
        import shutil, tempfile

        d = tempfile.mkdtemp(prefix="bgopt_oom_")
        self.addCleanup(shutil.rmtree, d, True)
        return d


if __name__ == "__main__":
    unittest.main()
