"""Tests that the kit integrates correctly with the pinned opt_core."""

import json
import os
import subprocess
import sys

import opt_core
from opt_core import gates as core_gates, manifest as core_manifest, report as core_report

from .. import _autoload, manifest as mf, modes, stack

OPT = os.path.dirname(os.path.dirname(os.path.abspath(stack.__file__)))


def _v(text):
    return tuple(int(x) for x in text.split("."))


def test_core_pin_holds_the_imported_core():
    """Check that the imported opt_core meets the pinned minimum version."""
    g = core_gates.core_pin_check(stack.PYPROJECT)
    assert g.ok, g.reason
    assert g.details["imported"]["version"] == opt_core.__version__ and _v(g.details["pinned"]["version"]) <= _v(
        opt_core.__version__
    ), g.details


def test_core_gate_passes_on_the_pinned_core():
    from .._core_gate import gate

    facts = gate(os.path.join(OPT, "boltz2_opt", "__init__.py"), "boltz2-opt")
    assert facts["installed"]["version"] == opt_core.__version__ and _v(facts["pinned"]["version"]) <= _v(
        opt_core.__version__
    ), facts


def test_autoload_restated_constants_equal_the_core_and_the_mode_table():
    assert _autoload.EXIT_NOT_ACTIVE == core_report.EXIT_NOT_ACTIVE == 3
    assert set(_autoload.MODES) == set(modes.MODE_NAMES)


def test_manifest_shape_is_the_kit_schema_plus_the_core_block(monkeypatch):
    monkeypatch.setattr(stack, "gpu_probe", lambda: None)
    m = mf.build("pred", "exact", report={"active": True}, evidence={}, inputs=[], outputs={}, rc=0)
    assert m["core"] == core_manifest.core_block()
    assert m["core"]["version"] == core_gates.core_pin_check(stack.PYPROJECT).details["imported"]["version"]
    expected = [
        "package", "package_version", "core", "written_utc", "route", "mode", "tier", "levers", "env_row", "kernels",
        "evidence_env", "pinned_route", "python", "platform", "gpu", "target_gpu", "gpu_class", "gpu_supported",
        "boltz_cache", "report", "evidence", "settings", "det", "staged_kit_files", "inputs", "outputs", "command",
        "rc", "kernels_census", "tally",
    ]
    assert list(m.keys()) == expected, [k for k in m if k not in expected] + [k for k in expected if k not in m]


def test_routed_kernels_are_the_cores_and_the_worker_runs_under_the_route(tmp_path, monkeypatch):
    """Check that the worker loads kernels from opt_core, not from copies in the kit."""
    from opt_core import kernels as core_kernels

    sums = stack.read_sums()
    for mode in modes.MODE_NAMES:
        for name in modes.routed_kernels(mode):
            doc = core_kernels.sums(name)
            assert doc["kind"] in ("module", "package"), (mode, name)
            shipped = {name + ".py"} if doc["kind"] == "module" else {f"{name}/{rel}" for rel in doc["files"]}
            assert not any(os.path.basename(f) == name + ".py" for f in modes.stage_files(mode)), (
                "a routed kernel must not be copied next to the worker"
            )
            carried = {
                rel
                for rel in sums
                if os.path.basename(rel) == name + ".py" or any(rel.endswith("/" + s) for s in shipped)
            }
            assert carried == set(), (
                f"the kit must not bundle a copy of a kernel that opt_core ships: {sorted(carried)}"
            )
            for param, rel in modes.kernel_exports(name).items():
                assert rel in sums and any(spec["param"] == param for spec in doc["exports"].values()), (
                    name,
                    param,
                    rel,
                )
    assert modes.routed_kernels("fast") == [] and modes.routed_kernels("big") == ["flash_triattn"], (
        "the TriMul kernels of every mode come from the opt_core dispatcher, by their opt_core names (no route or "
        "export from this checkout); big routes the flash kernel for n_gpu > 1"
    )
    assert modes.routed_kernels("off") == [] and modes.routed_kernels("exact") == []
    _split = lambda c: (c[: c.index("--kernels-route")], c[c.index("--") :])  # noqa: E731
    assert (
        _split(stack.worker_command("b.json", "big"))[0]
        == [
            sys.executable,
            "-m",
            "boltz2_opt.worker_launch",
            "--route",
            "flash_triattn",
            "--attach",
            "templ,trimul,transition,pairblock,pairfuse,sampler,exactln,waste,msa,msa2,templskip,atom,precision,xl,writer,prefetch",
        ]
        and _split(stack.worker_command("b.json", "big"))[1] == _split(stack.worker_command("b.json", "fast"))[1]
    ), (
        "big mode's worker uses fast mode's routes (plus the flash kernel for n_gpu > 1), the attachments of the "
        "fast optimizations it includes, the precision optimization and the xl attach hook (before the featurizer, "
        "after every Transition patch), with fast mode's worker command"
    )
    assert [a for a in modes.attachments("big") if a not in ("xl", "precision")] == [
        a for a in modes.attachments("fast") if a in modes.attachments("big")
    ], "big attaches fast mode's adapters in the same order (plus its own precision optimization and the xl hook)"
    assert stack.worker_command("b.json", "exact") == [
        sys.executable, "-m", "boltz2_opt.worker_launch",
        "--attach", ",".join(modes.attachments("exact")), "--kernels-route", "exact",
        "--kernels-expect", "cueq_triatt=engaged,cueq_trimul=engaged", "--kernels-settings", "defaults",
        "--kernels-ngpu", "1", "--kernels-mode", "exact", "--", "bz_worker.py", "--batch", "b.json", "--mode", "fast",
        "--kernels", "on", "--num_workers", "1", "--pipeline", "1", "--keep_on_gpu", "1",
    ], (
        "exact = the kernels-on configuration with the three opt_core adapters, with the "
        "KERNELS counts expecting both cuEquivariance accelerators enabled"
    )
    assert stack.kernels_opts("exact") == stack.worker_command("b.json", "exact")[5:15], (
        "the KERNELS options are stack.kernels_opts, between the attachments and the script"
    )
    assert (
        _split(stack.worker_command("b.json", "fast"))[0]
        == [sys.executable, "-m", "boltz2_opt.worker_launch", "--attach", ",".join(modes.attachments("fast"))]
        and _split(stack.worker_command("b.json", "fast"))[1] == _split(stack.worker_command("b.json", "exact"))[1]
    ), (
        "fast = exact mode's worker command (kernels on) with the Triton TriMul route, the same attachments and the "
        "fused MSA-module kernels' attach hook"
    )
    assert "FPF_TRIMUL_V4_CELLS" not in os.environ and modes.KERNEL_EXPORTS == {}, (
        "this checkout has no shape table: nothing exported for the opt_core Triton TriMul optimization (its own "
        "table covers every shape)"
    )
    r = stack.route_kernels(["flash_triattn"])
    assert (
        r["flash_triattn"]["resolved"] == r["flash_triattn"]["core_copy"] == core_kernels.carried_path("flash_triattn")
    ), "route_check already verified that the resolved file matches the opt_core copy"
    assert "flash_triattn" not in sys.modules, "the check resolves without importing"
    core_kernels.unroute("flash_triattn")
    # Check that the launcher loads the kernel from opt_core and rejects unknown names.
    import pytest

    pytest.importorskip(
        "torch",
        reason=(
            "the routed kernel module (flash_triattn) imports torch; the route and its check above do not need torch"
        ),
    )
    from .. import worker_launch

    script = tmp_path / "w.py"
    script.write_text(
        "import sys, json, flash_triattn\nprint(json.dumps({'argv': sys.argv, 'kernel': flash_triattn.__file__}))\n"
    )
    r = subprocess.run(
        [sys.executable, "-m", "boltz2_opt.worker_launch", "--route", "flash_triattn", "--", str(script), "--x", "1"],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        cwd=str(tmp_path),
    )
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["argv"] == [str(script), "--x", "1"] and os.path.realpath(out["kernel"]) == os.path.realpath(
        core_kernels.carried_path("flash_triattn")
    )
    assert "[boltz2-opt route] flash_triattn loaded from" in r.stderr
    assert worker_launch.main(["--route", "no_such_kernel", "--", str(script)]) == 3
