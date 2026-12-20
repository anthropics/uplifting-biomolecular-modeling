"""Test the CLI's modes end to end with a stub kit and upstream package."""

import json
import os
import subprocess
import sys
import tempfile

import pytest

from chrombpnet_opt import det, manifest, stack, stock_pred_bw
from . import _stubs

ARGS = ["-cm", "m.h5", "-r", "r.bed", "-g", "g.fa", "-c", "c.sizes", "-os", "p.stats", "-bw", "obs.bw"]
from chrombpnet_opt import registry

FORBIDDEN_PREFIXES = ("CHROMBPNET_OPT",)
FORBIDDEN_NAMES = registry.KIT_SWITCH_NAMES
# Environment variables that share kit prefixes but are not kit settings.
CALLER_BOOKKEEPING = {
    "CHROMBPNET_USER_DIR": "<kit>",
    "K1_BOOKKEEPING": "1",
    "CHROMBPNET_FASTKIT": "x",
    "CHROMBPNET_K1_NOTE": "y",
}
DIRTY = {
    "CHROMBPNET_OPT_DET": "0",
    "CHROMBPNET_FASTKIT_TAIL": "padded",
    "CHROMBPNET_K1_DIR": "/k1",
    "CHROMBPNET_DET_SUBPROCESS": "1",
    "K1_PREIMPORT": "0",
    "CHROMBPNET_OPT_MODEL": "/w/m.h5",
}
KIT_SWITCHES = [
    "CHROMBPNET_FASTKIT_TAIL",
    "CHROMBPNET_FASTKIT_TAIL_SOURCE",
    "CHROMBPNET_FASTKIT_RECORD",
    "CHROMBPNET_FASTKIT_GPU_CLASS_OVERRIDE",
    "K1_PREIMPORT",
    "K1_EXIT_TEARDOWN",
    "CHROMBPNET_K1_DIR",
    "CHROMBPNET_DET_SUBPROCESS",
    "CHROMBPNET_DET_SEED",
]


def mk(tmp_path, name="a", **kw):
    """Create a stub repository with a kit, plus a stub upstream package outside it.

    The package must be outside because mode `off` drops PYTHONPATH entries under the repository.
    """
    kit = _stubs.make_tree(str(tmp_path / name / "tree"), **kw)
    site = _stubs.make_stock_package(str(tmp_path / (name + "_site")))
    return kit, site


def run_cli(kit, args, extra_env=None, site=None, pythonpath_extra=()):
    env = _stubs.base_env(kit, extra_env)
    env["PYTHONPATH"] = os.pathsep.join([_stubs.OPT_DIR] + ([site] if site else []) + list(pythonpath_extra))
    # Run from a temporary directory outside the kit.
    return subprocess.run(
        [sys.executable, "-m", "chrombpnet_opt"] + args,
        env=env,
        cwd=tempfile.mkdtemp(prefix="cbp_opt_test_"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def test_off_env_proof(tmp_path):
    kit, site = mk(tmp_path)
    tree = os.path.dirname(os.path.dirname(kit))
    op = str(tmp_path / "out" / "p")
    dirty = dict(DIRTY, STUB_RC="7", CHROMBPNET_FASTKIT_GPU_CLASS_OVERRIDE="L40S")
    under_kit, under_tree, elsewhere = (
        os.path.join(kit, "torch"),
        os.path.join(tree, "opt"),
        str(tmp_path / "elsewhere"),
    )
    p = run_cli(
        kit,
        ["pred_bw", "--mode", "off", "-op", op] + ARGS,
        extra_env=dirty,
        site=site,
        pythonpath_extra=[under_kit, under_tree, elsewhere],
    )
    assert p.returncode == 7, p.stderr
    assert p.stdout.splitlines()[0] == "[chrombpnet-opt] NOT ACTIVE mode=off (original ChromBPNet)"
    assert p.stdout.splitlines()[1] == "[stub stock main] ran"
    call = json.load(open(op + "_stock_call.json"))
    assert call["argv"] == ["pred_bw", "-op", op] + ARGS
    assert [k for k in call["env"] if k.startswith(FORBIDDEN_PREFIXES) or k in FORBIDDEN_NAMES] == []
    assert all(m in stock_pred_bw.INERT_FINDER_MODULES for m in call["modules"]) and not [
        p for p in call["sys_path"] if p.startswith(kit)
    ]
    proof = json.load(open(os.path.join(os.path.dirname(op), stock_pred_bw.PROOF_FILENAME)))
    assert (
        proof["ok"]
        and proof["forbidden_present"] == []
        and proof["sys_path_under_kit"] == []
        and proof["sys_path_under_tree"] == []
    )
    assert (
        proof["autoload_armed"] is False
        and proof["kit_modules_loaded"] == []
        and proof["det"] is False
        and proof["det_hook_on_path"] is False
    )
    assert (
        proof["pythonpath"] == [_stubs.OPT_DIR, site, elsewhere]
        and proof["argv"][1:] == ["-op", op] + ARGS
        and proof["pid"]
        and proof["executable"] == sys.executable
    )
    # The launcher directory is not on sys.path when PYTHONSAFEPATH is set.
    assert isinstance(proof["launcher_dir_on_path"], bool) and proof["package_modules_loaded"] == []
    man = manifest.read(os.path.dirname(op))
    assert (
        man["schema"] == manifest.SCHEMA
        and man["mode"] == "off"
        and man["route"] == "stock_cli"
        and man["exit_code"] == 7
    )
    assert (
        man["env_proof"]["parent"]["ok"]
        and man["env_proof"]["parent"]["forbidden_present"] == []
        and man["det"]["on"] is False
    )
    assert man["env_proof"]["parent"]["pythonpath_dropped"] == [under_kit, under_tree]
    assert man["env_proof"]["child"]["ok"] and man["env_proof"]["child"]["pid"] == proof["pid"]
    assert "CHROMBPNET_FASTKIT_GPU_CLASS_OVERRIDE" in man["env_stripped"] and "K1_PREIMPORT" in man["env_stripped"]


def test_off_with_det(tmp_path):
    kit, site = mk(tmp_path)
    op = str(tmp_path / "out" / "p")
    p = run_cli(
        kit, ["pred_bw", "--mode", "off", "--det", "1", "-op", op] + ARGS, site=site, pythonpath_extra=["/elsewhere"]
    )
    assert p.returncode == 0, p.stderr
    env = json.load(open(op + "_stock_call.json"))["env"]
    hook = os.path.join(_stubs.fast_kit(kit), "tf", "det_subprocess")
    assert env["PYTHONPATH"].split(os.pathsep) == [hook, _stubs.OPT_DIR, site, "/elsewhere"]
    assert env["CHROMBPNET_DET_SUBPROCESS"] == "1" and env["CHROMBPNET_DET_SEED"] == det.SEED
    for k, v in det.TF_ENV.items():
        assert env[k] == v
    assert "CUBLAS_WORKSPACE_CONFIG" not in env
    assert env.get("CHROMBPNET_DET_SUBPROCESS_APPLIED", "").startswith("stub seed=" + det.SEED)
    proof = json.load(open(os.path.join(os.path.dirname(op), stock_pred_bw.PROOF_FILENAME)))
    assert (
        proof["ok"]
        and proof["det"]
        and proof["det_hook_on_path"]
        and proof["sys_path_under_kit"] == []
        and proof["forbidden_present"] == []
    )
    man = manifest.read(os.path.dirname(op))
    assert (
        man["det"]["on"]
        and man["det"]["seed_hook"] == "tf/det_subprocess/sitecustomize.py"
        and man["env_proof"]["parent"]["ok"]
        and man["env_proof"]["child"]["ok"]
    )


def test_off_needs_the_stock_package(tmp_path):
    kit, site = mk(tmp_path)
    # Shadow any installed chrombpnet so that the import fails.
    _stubs._write(os.path.join(site, "chrombpnet", "__init__.py"), "raise ModuleNotFoundError('chrombpnet')")
    op = str(tmp_path / "out" / "p")
    p = run_cli(kit, ["pred_bw", "--mode", "off", "-op", op] + ARGS, site=site)
    assert (
        p.returncode == 3 and p.stdout.splitlines()[0] == "[chrombpnet-opt] NOT ACTIVE mode=off (original ChromBPNet)"
    )
    assert "could not import chrombpnet" in p.stderr
    assert json.load(open(os.path.join(os.path.dirname(op), stock_pred_bw.PROOF_FILENAME)))["ok"]


def test_child_proof_from_names():
    proof = stock_pred_bw.env_proof(
        "/k",
        "/t",
        False,
        environ={"HOME": "/h", "PYTHONPATH": "/a"},
        path=["/a", "/x"],
        modules={"os": None},
        argv=["x"],
    )
    assert proof["ok"] and proof["pythonpath"] == ["/a"] and proof["forbidden_present"] == []
    proof = stock_pred_bw.env_proof(
        "/k",
        "/t",
        False,
        environ={"K1_PREIMPORT": "1", "CHROMBPNET_OPT": "fast", "K1_BOOKKEEPING": "1"},
        path=["/k/torch", "/t/opt"],
        modules={},
        argv=["x"],
    )
    assert (
        not proof["ok"]
        and proof["forbidden_present"] == ["CHROMBPNET_OPT", "K1_PREIMPORT"]
        and proof["sys_path_under_kit"] == ["/k/torch"]
        and proof["sys_path_under_tree"] == ["/t/opt"]
    )
    proof = stock_pred_bw.env_proof(
        "/k",
        "/t",
        True,
        environ={"CHROMBPNET_DET_SUBPROCESS": "1"},
        path=["/k/tf/det_subprocess"],
        modules={},
        argv=["x"],
    )
    assert proof["ok"] and proof["det_hook_on_path"] and proof["sys_path_under_kit"] == []
    assert stock_pred_bw.FORBIDDEN_PREFIXES == stack.STOCK_FORBIDDEN_PREFIXES == ("CHROMBPNET_OPT",)
    assert (
        tuple(sorted(stock_pred_bw.FORBIDDEN_NAMES))
        == tuple(sorted(stack.STOCK_FORBIDDEN_NAMES))
        == tuple(sorted(registry.KIT_SWITCH_NAMES))
        and stock_pred_bw.DET_NAMES == registry.KIT_SWITCH_DET_NAMES
    )


@pytest.mark.parametrize("gpu_class,route", [("H100", "k1"), (None, "keras_predict_fileorder")])
def test_fast_documented_line(tmp_path, gpu_class, route):
    kit, _ = mk(tmp_path)
    op = str(tmp_path / "out" / "p")
    extra = {"STUB_RC": "5", "CHROMBPNET_OPT_DET": "0", "CHROMBPNET_OPT_MODEL": "/w/m.h5", "HOME_X": "1"}
    if gpu_class:
        extra["STUB_GPU_CLASS"] = gpu_class
    p = run_cli(kit, ["pred_bw", "-op", op] + ARGS, extra_env=extra)
    assert p.returncode == 5, p.stderr
    gpu_word = gpu_class or "none"
    assert p.stdout.splitlines()[
        0
    ] == "[chrombpnet-opt] ACTIVE mode=fast route={} kit=0.0.0-stub gpu={} det=0 precision=tf32".format(route, gpu_word)
    assert p.stdout.splitlines()[1] == "[stub kit] ran"
    call = json.load(open(op + "_kit_call.json"))
    assert call["argv"] == ["-op", op] + ARGS
    assert call["python"] == sys.executable
    assert not [k for k in call["env"] if k.startswith("CHROMBPNET_OPT")]
    assert call["env"]["HOME_X"] == "1"
    man = manifest.read(os.path.dirname(op))
    assert (
        man["mode"] == "fast"
        and man["route"] == route
        and man["exit_code"] == 5
        and man["kit"]["version"] == "0.0.0-stub"
    )
    assert (
        man["arm_argv"]
        == [sys.executable, os.path.join(_stubs.fast_kit(kit), "tf", "pred_bw_fast.py"), "-op", op] + ARGS
    )
    assert man["kit"]["integrity"]["missing"] == [] and man["kit"]["integrity"]["scope"] == "route"


def test_fast_exit_rule_from_the_run_record(tmp_path):
    kit, _ = mk(tmp_path)
    n = [0]

    def pred(extra=(), **env):
        n[0] += 1
        op = str(tmp_path / "out{}".format(n[0]) / "p")
        e = {"STUB_GPU_CLASS": "H100", "CHROMBPNET_OPT_DET": "0"}
        e.update(env)
        p = run_cli(kit, ["pred_bw", *extra, "-op", op] + ARGS, extra_env=e)
        return p, manifest.read(os.path.dirname(op)), op

    p, man, op = pred()
    assert p.returncode == 0, p.stderr
    assert (
        man["route"] == "k1"
        and man["partial"] == []
        and man["gated"] == []
        and "allow_partial" not in man
        and man["incomplete"] is None
    )
    assert man["levers_applied"] == ["forward_route"] and man["exit_code"] == 0 and man["job_rc"] == 0
    assert [it["prefix"] for it in man["kit_record"]["items"]] == [op] and man["kit_record"]["items"][0][
        "forward"
    ] == "k1 (stub)"
    assert sorted(os.listdir(os.path.dirname(op))) == [
        "opt_manifest.json",
        "p_chrombpnet.bw",
        "p_chrombpnet_preds.bed",
        "p_kit_call.json",
    ]
    assert (
        "partial=none gated=0 incomplete=none" in p.stderr
        and "PARTIAL" not in p.stderr
        and p.stdout.splitlines()[0].startswith("[chrombpnet-opt] ACTIVE mode=fast route=k1 ")
    )
    assert not [l for l in p.stdout.splitlines() if "NOT ACTIVE" in l or "PARTIAL" in l]
    p, man, op = pred(STUB_STAMP_FORWARD="tf_function", STUB_STAMP_SKIPPED="the custom kernels cannot start (stub)")
    assert p.returncode == 0, p.stderr
    assert (
        "WARNING: the run finished, but not with the expected speed-ups: forward_route: p: ran with tf_function "
        "instead of k1: the custom kernels cannot start (stub)" in p.stderr
    )
    assert "PARTIAL" not in p.stderr
    assert (
        man["partial"] == ["forward_route"]
        and man["exit_code"] == 0
        and man["job_rc"] == 0
        and man["levers_applied"] == []
    )
    assert os.path.isfile(op + "_chrombpnet.bw") and "partial=forward_route gated=0" in p.stderr
    assert (
        run_cli(
            kit,
            ["pred_bw", "--unknown-flag", "-op", op] + ARGS,
            extra_env={"STUB_GPU_CLASS": "H100", "STUB_STAMP_FORWARD": "tf_function"},
        ).returncode
        == 0
    )
    p, man, op = pred(STUB_REFUSED="the custom Triton kernels could not be imported (ImportError: stub)")
    assert p.returncode == 3, p.stdout + p.stderr
    assert (
        p.stdout.splitlines()[-1]
        == "[chrombpnet-opt] NOT ACTIVE mode=fast reason=the custom Triton kernels could not be "
        "imported (ImportError: stub) (exit code 3). If you trust the model file, use --mode off to "
        "run the original ChromBPNet."
    )
    assert (
        man["refused"] == "the custom Triton kernels could not be imported (ImportError: stub)"
        and man["exit_code"] == 3
        and man["job_rc"] == 3
        and "partial=refused" in p.stderr
    )
    assert not os.path.isfile(op + "_chrombpnet.bw")
    p, man, op = pred(K1_NUM_WARPS="8", CHROMBPNET_FASTKIT_TAIL="stock")
    assert p.returncode == 0, p.stderr
    assert (
        "[chrombpnet-opt] NOTE: ignoring CHROMBPNET_FASTKIT_TAIL,K1_NUM_WARPS (set in the environment, but "
        "reserved for chrombpnet-opt)." in p.stderr.splitlines()
    )
    assert (
        man["ignored"] == ["CHROMBPNET_FASTKIT_TAIL", "K1_NUM_WARPS"]
        and {"CHROMBPNET_FASTKIT_TAIL", "K1_NUM_WARPS"} <= set(man["env_stripped"])
        and man["partial"] == []
    )
    call = json.load(open(op + "_kit_call.json"))
    assert "K1_NUM_WARPS" not in call["env"] and "CHROMBPNET_FASTKIT_TAIL" not in call["env"]
    p, man, op = pred(STUB_STAMP_SKIPPED="the faster dilated convolution is off (stub)")
    assert p.returncode == 0, p.stderr
    assert man["partial"] == [] and man["gated"] == ["the faster dilated convolution is off (stub)"]
    assert "[chrombpnet-opt] NOTE: the faster dilated convolution is off" in p.stderr and "gated=1" in p.stderr
    p, man, op = pred(STUB_NO_RECORD="1")
    assert (
        p.returncode == 3
        and man["partial"] == ["forward_route"]
        and "NOT ACTIVE: could not confirm that the speed-ups ran: forward_route: p: the run left no record" in p.stdout
        and man["incomplete"] is None
    )
    assert man["kit_record"] == {"kit": "chrombpnet_fastkit", "items": []}
    p, man, op = pred(STUB_NO_OUTPUTS="1")
    assert p.returncode == 1, p.stderr
    assert (
        man["incomplete"] == "0/1"
        and man["partial"] == []
        and man["exit_code"] == 1
        and man["job_rc"] == 0
        and "incomplete=0/1" in p.stderr
    )
    p, man, op = pred(STUB_RC="5", STUB_STAMP_FORWARD="tf_function")
    assert p.returncode == 5 and man["exit_code"] == 5 and man["job_rc"] == 5 and man["partial"] == ["forward_route"]
    bed = tmp_path / "regions.bed"
    bed.write_text("chr1\t100\t200\n" * 4)
    data = {
        "CHROMBPNET_OPT_MODEL": "m.h5",
        "CHROMBPNET_OPT_GENOME": "g.fa",
        "CHROMBPNET_OPT_CHROM_SIZES": "c.sizes",
        "CHROMBPNET_OPT_REGIONS": str(bed),
        "STUB_GPU_CLASS": "H100",
        "STUB_STAMP_FORWARD": "tf_function",
    }
    p = run_cli(kit, ["warm", "--mode", "fast", "--n", "2", "--out", str(tmp_path / "warm1")], extra_env=data)
    assert p.returncode == 0, p.stderr
    assert (
        "Warm-up finished (mode fast, 2 regions, exit code 0," in p.stderr
        and "WARNING: the run finished, but not" in p.stdout + p.stderr
    )
    data_ok = dict(data)
    data_ok.pop("STUB_STAMP_FORWARD")
    p = run_cli(kit, ["warm", "--mode", "fast", "--n", "2", "--out", str(tmp_path / "warm2")], extra_env=data_ok)
    assert p.returncode == 0, p.stderr
    assert (
        "Warm-up finished (mode fast, 2 regions, exit code 0," in p.stderr
        and manifest.read(str(tmp_path / "warm2"))["partial"] == []
    )


def test_items_exit_rule_from_the_run_record(tmp_path):
    """Check the exit code of a multi-item `pred_bw --items` run."""
    kit, _ = mk(tmp_path)
    bed = tmp_path / "a.bed"
    bed.write_text("chr1\t1000\t3000\t.\t0\t.\t0\t0\t0\t1000\n")
    n = [0]

    def items(extra=(), **env):
        n[0] += 1
        d = tmp_path / "items{}".format(n[0])
        d.mkdir()
        items_path = d / "items.tsv"
        items_path.write_text(
            "# regions\toutput_prefix\tstats\n"
            + "".join("{}\t{}\t{}\n".format(bed, d / name, d / (name + ".stats")) for name in ("a", "b", "c"))
        )
        e = {"STUB_GPU_CLASS": "H100", "CHROMBPNET_OPT_DET": "0"}
        e.update(env)
        p = run_cli(
            kit,
            ["pred_bw", *extra, "--items", str(items_path), "-cm", "m.h5", "-g", "g.fa", "-c", "c.sizes"],
            extra_env=e,
        )
        return p, manifest.read(str(d)), str(items_path)

    p, man, items_path = items()
    assert p.returncode == 0, p.stdout + p.stderr
    assert (
        p.stdout.splitlines()[0].endswith(" multi=3")
        and man["partial"] == []
        and man["incomplete"] is None
        and man["levers_applied"] == ["forward_route"]
    )
    assert [it["prefix"] for it in man["kit_record"]["items"]] == [
        os.path.join(os.path.dirname(items_path), name) for name in ("a", "b", "c")
    ]
    assert not [
        f
        for f in os.listdir(os.path.dirname(items_path))
        if f.endswith(".json") and f != "opt_manifest.json" and not f.endswith("_kit_call.json")
    ]
    p, man, items_path = items(STUB_STAMP_FORWARD="tf_function")
    assert p.returncode == 0, p.stdout + p.stderr
    assert "WARNING: " in p.stderr and all(
        "forward_route: %s: ran with tf_function instead of k1" % name in p.stderr for name in "abc"
    )
    assert (
        man["partial"] == ["forward_route"]
        and man["exit_code"] == 0
        and man["job_rc"] == 0
        and len(man["partial_reasons"]) == 3
    )
    p, man, items_path = items(STUB_RECORD_SHORT="1")
    assert p.returncode == 1, p.stdout + p.stderr
    assert (
        man["incomplete"] == "2/3"
        and man["partial"] == []
        and man["exit_code"] == 1
        and man["job_rc"] == 0
        and "incomplete=2/3" in p.stderr
    )


@pytest.mark.parametrize(
    "env, code, errors",
    [
        ({}, 0, []),
        ({"STUB_RC": "5"}, 5, ["pred_bw failed with exit code 5."]),
        ({"STUB_NO_OUTPUTS": "1"}, 1, ["some output files were not written."]),
    ],
)
def test_default_output_has_the_mode_and_errors(tmp_path, env, code, errors):
    kit, _ = mk(tmp_path)
    p = run_cli(
        kit, ["pred_bw", "-op", str(tmp_path / "p")] + ARGS, dict(env, STUB_GPU_CLASS="H100", MODEL_OPT_VERBOSE="")
    )
    assert p.returncode == code and p.stdout.startswith("[chrombpnet-opt] ACTIVE mode=fast "), p.stdout + p.stderr
    assert [l for l in p.stderr.splitlines() if l.startswith("[chrombpnet-opt]")] == [
        "[chrombpnet-opt] ERROR: " + e for e in errors
    ]


def test_partial_line_family_grammar():
    from chrombpnet_opt import report

    assert (
        report.partial_line("forward_route: p: why", 3)
        == "[chrombpnet-opt] NOT ACTIVE: could not confirm that the speed-ups ran: forward_route: p: why (exit code "
        "3). Use --mode off to run the original ChromBPNet."
    )
    from chrombpnet_opt import cli

    assert cli.EXIT_INACTIVE == 3 and report.partial_line("d", cli.EXIT_INACTIVE).endswith(
        " (exit code 3). Use --mode off to run the original ChromBPNet."
    )
    assert (
        report.ignored_line(["K1_PREIMPORT", "CHROMBPNET_K1_DIR"], "why")
        == "[chrombpnet-opt] NOTE: ignoring K1_PREIMPORT,CHROMBPNET_K1_DIR (why)."
    )


@pytest.mark.parametrize("name", KIT_SWITCHES)
def test_named_mode_ignores_kit_switches(tmp_path, name):
    kit, _ = mk(tmp_path)
    op = str(tmp_path / "out" / "p")
    line = "[chrombpnet-opt] NOTE: ignoring {} (set in the environment, but reserved for chrombpnet-opt).".format(name)
    p = run_cli(kit, ["pred_bw", "--mode", "fast", "-op", op] + ARGS, extra_env={name: "1", "STUB_GPU_CLASS": "H100"})
    assert p.returncode == 0, p.stderr
    assert (
        p.stdout.splitlines()[0]
        == "[chrombpnet-opt] ACTIVE mode=fast route=k1 kit=0.0.0-stub gpu=H100 det=0 precision=tf32"
        and line in p.stderr.splitlines()
    ), p.stdout + p.stderr
    assert json.load(open(op + "_kit_call.json"))["env"].get(name) != "1"
    assert name in manifest.read(os.path.dirname(op))["env_stripped"]
    p = run_cli(kit, ["check", "--mode", "fast"], extra_env={name: "1", "STUB_GPU_CLASS": "H100"})
    assert (
        p.returncode == 0
        and p.stdout.splitlines()[0].startswith("[chrombpnet-opt] ACTIVE mode=fast route=k1 ")
        and line in p.stderr.splitlines()
    ), p.stdout + p.stderr


def test_switch_names_are_the_kits_own(tmp_path):
    """Check that only the kit's own variables are removed, not others sharing its prefixes."""
    import re

    kit, _ = mk(tmp_path)
    op = str(tmp_path / "out" / "p")
    shaped = dict(CALLER_BOOKKEEPING, CHROMBPNET_USER_DIR=kit, STUB_GPU_CLASS="H100")
    p = run_cli(kit, ["pred_bw", "--mode", "fast", "-op", op] + ARGS, extra_env=shaped)
    assert p.returncode == 0, p.stderr
    assert (
        p.stdout.splitlines()[0]
        == "[chrombpnet-opt] ACTIVE mode=fast route=k1 kit=0.0.0-stub gpu=H100 det=0 precision=tf32"
    )
    env = json.load(open(op + "_kit_call.json"))["env"]
    assert env["CHROMBPNET_USER_DIR"] == kit and env["K1_BOOKKEEPING"] == "1"
    p = run_cli(kit, ["check", "--mode", "fast"], extra_env=shaped)
    assert p.returncode == 0 and p.stdout.splitlines()[0].startswith("[chrombpnet-opt] ACTIVE mode=fast")
    assert stack.kit_switches_set(shaped) == [] and stack.kit_switches_set(dict(shaped, K1_NUM_WARPS="4")) == [
        "K1_NUM_WARPS"
    ]
    assert (
        len(registry.KIT_SWITCH_NAMES) == 16
        and len(set(registry.KIT_SWITCH_NAMES)) == 16
        and set(registry.KIT_SWITCH_DET_NAMES) <= set(registry.KIT_SWITCH_NAMES)
    )
    for name in registry.KIT_SWITCH_NAMES:
        assert re.match(r"^(CHROMBPNET_(DET|FASTKIT|JIT|K1)_|K1_)[A-Z0-9_]+$", name), name
    real, real_ho = _stubs.real_kit(), _stubs.real_kit("kit_host")
    if real and real_ho:
        pat = re.compile(r"""(?:os\.environ(?:\.get)?\s*[\[(]|getenv\()\s*['"]([A-Z0-9_]+)['"]""")
        found = set()
        for root in (os.path.join(real_ho, "tf"), os.path.join(real, "torch")):
            for dp, dns, fns in os.walk(root):
                dns[:] = [d for d in dns if d != "vendor"]
                for fn in fns:
                    if fn.endswith(".py") and not fn.startswith("test_"):
                        found |= set(pat.findall(open(os.path.join(dp, fn), encoding="utf-8", errors="replace").read()))
        framework = {
            "TRITON_CACHE_DIR", "CUDA_CACHE_PATH", "CUDA_CACHE_MAXSIZE", "TF_DETERMINISTIC_OPS",
            "TF_FORCE_GPU_ALLOW_GROWTH", "NPY_DISABLE_CPU_FEATURES", "PYTHONPATH", "MODEL_OPT_VERBOSE",
        }
        expect = set(registry.KIT_SWITCH_NAMES) - {"K1_EXIT_TEARDOWN"}
        assert found - framework == expect, sorted((found - framework) ^ expect)
        assert (
            "K1_EXIT_TEARDOWN"
            in open(os.path.join(real, "torch", "chrombpnet_k1", "_exit.py"), encoding="utf-8").read()
        )
        assert not os.path.exists(os.path.join(real, "tf"))


def test_det_names_are_the_packages_under_det(tmp_path):
    kit, _ = mk(tmp_path)
    op = str(tmp_path / "out" / "p")
    extra = {"CHROMBPNET_DET_SUBPROCESS": "1", "CHROMBPNET_DET_SEED": "0", "STUB_GPU_CLASS": "H100"}
    p = run_cli(kit, ["pred_bw", "--mode", "exact", "-op", op] + ARGS, extra_env=extra)
    assert p.returncode == 0, p.stderr
    assert (
        p.stdout.splitlines()[0]
        == "[chrombpnet-opt] ACTIVE mode=exact route=k1 kit=0.0.0-stub gpu=H100 det=1 precision=fp32"
    )
    p = run_cli(kit, ["pred_bw", "--mode", "fast", "-op", op] + ARGS, extra_env=extra)
    assert (
        p.returncode == 0
        and "[chrombpnet-opt] NOTE: ignoring CHROMBPNET_DET_SEED,CHROMBPNET_DET_SUBPROCESS (" in p.stderr
        and p.stdout.splitlines()[0].endswith("det=0 precision=tf32")
    ), p.stdout + p.stderr
    env = json.load(open(op + "_kit_call.json"))["env"]
    assert "CHROMBPNET_DET_SEED" not in env and "CHROMBPNET_DET_SUBPROCESS" not in env
    assert (
        stack.kit_switches_set(
            {"CHROMBPNET_DET_SUBPROCESS": "1", "CHROMBPNET_DET_SEED": "0", "HOME": "/h"}, det_on=True
        )
        == []
    )
    assert stack.kit_switches_set(
        {"CHROMBPNET_DET_SUBPROCESS": "1", "K1_PREIMPORT": "1", "K1_BOOKKEEPING": "1"}, det_on=False
    ) == ["CHROMBPNET_DET_SUBPROCESS", "K1_PREIMPORT"]


def test_exact_composes_the_recipe_k1_pin(tmp_path):
    kit, _ = mk(tmp_path)
    op = str(tmp_path / "out" / "p")
    p = run_cli(kit, ["pred_bw", "--mode", "exact", "-op", op] + ARGS, extra_env={"STUB_GPU_CLASS": "H100"})
    assert p.returncode == 0, p.stderr
    assert (
        p.stdout.splitlines()[0]
        == "[chrombpnet-opt] ACTIVE mode=exact route=k1 kit=0.0.0-stub gpu=H100 det=1 precision=fp32"
    )
    env = json.load(open(op + "_kit_call.json"))["env"]
    assert (
        env["PYTHONPATH"].split(os.pathsep)[0] == os.path.join(_stubs.fast_kit(kit), "tf", "det_subprocess")
        and env["CHROMBPNET_DET_SUBPROCESS"] == "1"
    )
    assert env["CUBLAS_WORKSPACE_CONFIG"] == det.K1_ENV["CUBLAS_WORKSPACE_CONFIG"]
    assert "CUBLAS_WORKSPACE_CONFIG" not in det.env(_stubs.fast_kit(kit), {}, route="tf_function")


def test_exact_runs_stock_without_a_bitwise_triton_route(tmp_path):
    kit, site = mk(tmp_path)
    op = str(tmp_path / "p")
    p = run_cli(kit, ["pred_bw", "--mode", "exact", "-op", op] + ARGS, {"STUB_GPU_CLASS": "A100"}, site)
    assert p.returncode == 0 and "WARNING" in p.stderr and not os.path.exists(op + "_kit_call.json"), (
        p.stdout + p.stderr
    )
    assert "TF_DETERMINISTIC_OPS" in json.loads((tmp_path / "p_stock_call.json").read_text())["env"]
    p = run_cli(kit, ["check", "--mode", "exact"], extra_env={"STUB_GPU_CLASS": "A100"})
    assert p.returncode == 0 and "route=stock_cli" in p.stdout, p.stdout + p.stderr
    p = run_cli(kit, ["pred_bw", "--mode", "fast", "-op", op] + ARGS, extra_env={"STUB_GPU_CLASS": "A100"})
    assert (
        p.returncode == 0
        and p.stdout.splitlines()[0]
        == "[chrombpnet-opt] ACTIVE mode=fast route=k1 kit=0.0.0-stub gpu=A100 det=0 precision=tf32"
    ), p.stdout + p.stderr
    p = run_cli(kit, ["check", "--mode", "exact"], extra_env={"STUB_GPU_CLASS": "H100"})
    assert p.returncode == 0 and p.stdout.splitlines() == [
        "[chrombpnet-opt] ACTIVE mode=exact route=k1 kit=0.0.0-stub gpu=H100 det=1 precision=fp32"
    ]


def test_det_is_the_stock_arms_setting(tmp_path):
    """Check that `--det` is accepted only with mode `off`.

    Mode `exact` should match `off --det 1`, which is upstream with TensorFlow's determinism settings.
    """
    kit, _ = mk(tmp_path)
    op = str(tmp_path / "out" / "p")
    for m in ("fast", "exact"):
        for d in ("0", "1"):
            p = run_cli(
                kit, ["pred_bw", "--mode", m, "--det", d, "-op", op] + ARGS, extra_env={"STUB_GPU_CLASS": "H100"}
            )
            assert (
                p.returncode == 2
                and "--det is only for --mode off" in p.stderr
                and "Remove --det {} to use --mode {}.".format(d, m) in p.stderr
            ), (m, d, p.stderr)
            p = run_cli(kit, ["check", "--mode", m, "--det", d], extra_env={"STUB_GPU_CLASS": "H100"})
            assert p.returncode == 2, (m, d, p.stderr)
    p = run_cli(
        kit,
        ["pred_bw", "--mode", "fast", "-op", op] + ARGS,
        extra_env={"CHROMBPNET_OPT_DET": "1", "STUB_GPU_CLASS": "H100"},
    )
    assert p.returncode == 3 and p.stdout.startswith(
        "[chrombpnet-opt] NOT ACTIVE mode=fast reason=CHROMBPNET_OPT_DET=1 cannot be used with --mode fast"
    ), p.stdout + p.stderr
    p = run_cli(
        kit,
        ["pred_bw", "--mode", "exact", "-op", op] + ARGS,
        extra_env={"CHROMBPNET_OPT_DET": "1", "STUB_GPU_CLASS": "H100"},
    )
    assert (
        p.returncode == 0
        and p.stdout.splitlines()[0]
        == "[chrombpnet-opt] ACTIVE mode=exact route=k1 kit=0.0.0-stub gpu=H100 det=1 precision=fp32"
    ), p.stdout + p.stderr
    p = run_cli(kit, ["pred_bw", "--mode", "off", "--det", "1", "-op", op] + ARGS)
    assert (
        p.stdout.splitlines()[0] == "[chrombpnet-opt] NOT ACTIVE mode=off (original ChromBPNet)"
        and "det=1" in [l for l in p.stderr.splitlines() if " EXIT " in l][-1]
    ), p.stdout + p.stderr
    p = run_cli(kit, ["check", "--mode", "off", "--det", "0"])
    assert p.returncode == 0 and p.stdout.splitlines() == [
        "[chrombpnet-opt] NOT ACTIVE mode=off (original ChromBPNet)"
    ], p.stdout + p.stderr


def test_mode_disagreement_is_usage(tmp_path):
    kit, _ = mk(tmp_path)
    p = run_cli(kit, ["check", "--mode", "off"], extra_env={"CHROMBPNET_OPT": "fast"})
    assert p.returncode == 2 and "disagrees" in p.stderr


def test_check_no_gpu_and_exit_codes(tmp_path):
    kit, _ = mk(tmp_path)
    p = run_cli(kit, ["check", "--mode", "fast", "--json"])
    assert p.returncode == 0, p.stderr
    lines = p.stdout.split("\n", 1)
    assert (
        lines[0] == "[chrombpnet-opt] ACTIVE mode=fast route=keras_predict_fileorder kit=0.0.0-stub "
        "gpu=none det=0 precision=tf32"
    )
    rep = json.loads(lines[1])
    assert (
        rep["dry_run"]
        and rep["gpu"]["available"] is False
        and rep["applied"].startswith("none in this process")
        and rep["kit_integrity"]["scope"] == "full"
    )
    p = run_cli(kit, ["check", "--mode", "exact"], extra_env={"STUB_GPU_CLASS": "H100"})
    assert p.stdout.splitlines() == [
        "[chrombpnet-opt] ACTIVE mode=exact route=k1 kit=0.0.0-stub gpu=H100 det=1 precision=fp32"
    ]
    p = run_cli(kit, ["check", "--mode", "off"])
    assert p.returncode == 0 and p.stdout.splitlines() == ["[chrombpnet-opt] NOT ACTIVE mode=off (original ChromBPNet)"]
    p = run_cli(str(tmp_path / "nokit" / "kit"), ["check", "--mode", "fast"])
    assert p.returncode == 3 and p.stdout.startswith(
        "[chrombpnet-opt] NOT ACTIVE mode=fast reason=incomplete installation"
    )
    p = run_cli(kit, ["check", "--mode", "fast"], extra_env={"STUB_GPU_CLASS": "H100", "MODEL_OPT_TARGET_GPU": "H200"})
    assert p.returncode == 0


def test_kit_files_missing_gate(tmp_path):
    """Check that a missing required kit file blocks activation."""
    kit, _ = mk(tmp_path)
    ho = _stubs.fast_kit(kit)
    os.remove(os.path.join(ho, "tf", "det_subprocess", "sitecustomize.py"))
    p = run_cli(kit, ["pred_bw", "-op", str(tmp_path / "o" / "p")] + ARGS)
    assert p.returncode == 3 and "are missing: kit_host/tf/det_subprocess/sitecustomize.py" in p.stdout
    p = run_cli(kit, ["check", "--mode", "fast"])
    assert p.returncode == 3 and "are missing: kit_host/tf/det_subprocess/sitecustomize.py" in p.stdout


def test_enable_status_idempotent(tmp_path):
    kit, _ = mk(tmp_path)
    code = (
        "import chrombpnet_opt, json, sys\n"
        "r1 = chrombpnet_opt.enable('fast'); r2 = chrombpnet_opt.enable('fast'); r3 = chrombpnet_opt.enable('off')\n"
        "print(json.dumps([r1 is r2, r1['active'], r1['route'], r3['active'], r3['reason'], chrombpnet_opt.status() "
        "is r1]))\n"
    )
    p = subprocess.run(
        [sys.executable, "-c", code],
        env=_stubs.base_env(kit, {"STUB_GPU_CLASS": "H100"}),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert p.returncode == 0, p.stderr
    out = p.stdout.splitlines()
    assert out[0] == "[chrombpnet-opt] ACTIVE mode=fast route=k1 kit=0.0.0-stub gpu=H100 det=0 precision=tf32"
    same, active, route, active3, reason3, is_status = json.loads(out[-1])
    assert (
        same
        and active
        and route == "k1"
        and not active3
        and "already activated in mode 'fast'" in reason3
        and is_status
    )


def test_check_refuses_an_unknown_flag(tmp_path):
    kit, _ = mk(tmp_path)
    assert run_cli(kit, ["check", "--mode", "fast", "--unknown-flag"]).returncode == 2


def test_child_proof_admits_the_package_root_only():
    """Check that the child's sys.path may hold the package root but not a kit directory."""
    here = os.path.dirname(os.path.abspath(stock_pred_bw.__file__))
    root = os.path.dirname(here)
    tree = os.path.dirname(root)
    kit = os.path.join(root, "kit_host")
    proof = stock_pred_bw.env_proof(kit, tree, False, environ={}, path=[root, here, "/x"], modules={}, argv=["x"])
    assert (
        proof["ok"]
        and proof["sys_path_under_tree"] == []
        and proof["sys_path_under_kit"] == []
        and proof["package_root_on_path"] is True
    )
    kit_dir, other = os.path.join(kit, "tf"), os.path.join(tree, "stock")
    proof = stock_pred_bw.env_proof(kit, tree, False, environ={}, path=[root, kit_dir, other], modules={}, argv=["x"])
    assert not proof["ok"] and proof["sys_path_under_kit"] == [kit_dir] and proof["sys_path_under_tree"] == [other]
    proof = stock_pred_bw.env_proof(
        kit, tree, False, environ={}, path=[root], modules={"chrombpnet_fastkit": None}, argv=["x"]
    )
    assert not proof["ok"] and proof["kit_modules_loaded"] == ["chrombpnet_fastkit"]


def test_stock_model_flags_pass_through(tmp_path):
    """Check that -cmb and -bm pass through to the kit unchanged."""
    kit, _ = mk(tmp_path)
    op = str(tmp_path / "out" / "p")
    both = ["-cm", "m.h5", "-cmb", "nb.h5", "-bm", "b.h5", "-r", "r.bed", "-g", "g.fa", "-c", "c.sizes"]
    p = run_cli(
        kit,
        ["pred_bw", "--mode", "fast", "-op", op] + both,
        extra_env={"STUB_GPU_CLASS": "H100", "CHROMBPNET_OPT_DET": "0"},
    )
    assert p.returncode == 0, p.stdout + p.stderr
    assert (
        p.stdout.splitlines()[0]
        == "[chrombpnet-opt] ACTIVE mode=fast route=k1 kit=0.0.0-stub gpu=H100 det=0 precision=tf32"
    )
    assert json.load(open(op + "_kit_call.json"))["argv"] == ["-op", op] + both
    op2 = str(tmp_path / "out2" / "p")
    only = ["-bm", "b.h5", "-r", "r.bed", "-g", "g.fa", "-c", "c.sizes"]
    p = run_cli(
        kit,
        ["pred_bw", "--mode", "fast", "-op", op2] + only,
        extra_env={"STUB_GPU_CLASS": "H100", "CHROMBPNET_OPT_DET": "0", "STUB_STAMP_FORWARD": "tf_function"},
    )
    assert p.returncode == 0, p.stdout + p.stderr
    assert (
        p.stdout.splitlines()[0]
        == "[chrombpnet-opt] ACTIVE mode=fast route=tf_function kit=0.0.0-stub gpu=H100 det=0 precision=tf32"
    )
    man = manifest.read(os.path.dirname(op2))
    assert man["route"] == "tf_function" and man["partial"] == [] and man["levers_applied"] == ["forward_route"]
    assert (
        stack.has_cm_model(["-cm", "x"])
        and stack.has_cm_model(["--chrombpnet-model=x"])
        and not stack.has_cm_model(["-cmb", "x", "--chrombpnet-model-nb", "y", "-bm", "z"])
    )
