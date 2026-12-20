"""Tests for the CLI, output listing, upstream pins and exit-code reporting."""

import json
import argparse
import os
import re
import subprocess
import sys
import tarfile

import pytest

from rfdiffusion1_opt import _autoload, report, cli, design, modes, outputs, serve, stack, stock_cli, upstream_args
from rfdiffusion1_opt.tests._stubs import good_box, write_case_outputs, pkg_pythonpath

TREE = stack.tree_root()
P = "[rfdiffusion1-opt]"


def test_cli_usage(capsys):
    assert cli.main([]) == 2
    with pytest.raises(SystemExit):
        cli.main(["bogus", "--mode", "exact", "--pack", "4"])
    capsys.readouterr()
    assert cli.main(["design", "--mode", "exact"]) == 2
    io = capsys.readouterr()
    assert "no target was given" in io.err and "NOT ACTIVE" not in io.err and io.out == ""
    with pytest.raises(SystemExit) as ex:
        cli.main(
            [
                "design",
                "--mode",
                "exact",
                "--input",
                os.path.join(stack.kit_dir("fast_inference"), "tests", "cases_public.json"),
                "--out_dir",
                "o",
            ]
        )
    assert ex.value.code == 2 and "unrecognized arguments: --input" in capsys.readouterr().err
    assert cli.main(["design", "--mode", "exact", "--pack", "2", "inference.num_designs=4"]) == 2
    assert cli.VERBS == ("design", "check", "warm") and cli.EXIT_USAGE == 2


def test_hydra_flags_ride_with_the_overrides(monkeypatch, capsys, tmp_path):
    """Check that Hydra flags go with the overrides to upstream in mode `off`."""
    split = upstream_args.split_hydra_flags
    assert split(
        [
            "design", "--mode", "off", "--config-name", "symmetry", "inference.input_pdb=x.pdb",
            "--cfg", "job", "--resolve",
        ]
    ) == (
        ["--config-name", "symmetry", "--cfg", "job", "--resolve"],
        ["design", "--mode", "off", "inference.input_pdb=x.pdb"],
    )
    assert split(["-cn", "base", "--config-name=symmetry", "--info", "config", "--info", "x=1"]) == (
        ["-cn", "base", "--config-name=symmetry", "--info", "config", "--info"],
        ["x=1"],
    )
    assert split(["design", "--pack", "2", "--det", "1", "--dry-run", "warm", "--out_dir", "o"]) == (
        [],
        ["design", "--pack", "2", "--det", "1", "--dry-run", "warm", "--out_dir", "o"],
    )
    assert set(upstream_args.HYDRA_FLAGS) >= {
        "--config-name", "-cn", "--config-path", "-cp", "--config-dir", "-cd", "--cfg", "-c", "--package", "-p",
        "--resolve", "--run", "--multirun", "-m", "--shell-completion", "-sc", "--hydra-help", "--info", "-i",
    }
    assert "--help" not in upstream_args.HYDRA_FLAGS and "-h" not in upstream_args.HYDRA_FLAGS
    good_box(monkeypatch)
    pdb = os.path.join(stack.kit_dir("fast_inference"), "inputs_public", "insulin_target.pdb")
    target = [
        f"inference.input_pdb={pdb}",
        "contigmap.contigs=[A1-115/0 80-80]",
        f"inference.output_prefix={tmp_path / 'run' / 'd'}",
        "inference.num_designs=2",
    ]
    capsys.readouterr()
    assert cli.main(["design", "--mode", "off", "--config-name", "symmetry", *target, "--dry-run"]) == 0
    out = json.loads(capsys.readouterr().out)
    cmd = out["stock_cmds"][0]
    assert (
        cmd[cmd.index("--") + 1 : cmd.index("--") + 3] == ["--config-name", "symmetry"]
        and cmd[cmd.index("--") + 3 : cmd.index("--") + 3 + len(target)] == target
    )
    stack.reset_for_tests()
    assert cli.main(["design", "--mode", "exact", *target, "--config-name", "symmetry", "--dry-run"]) == 0
    io = capsys.readouterr()
    assert (
        "WARNING: using --mode off, which is slower, because exact mode does not support the config file symmetry.yaml"
        in io.err
    )
    assert json.loads(io.out)["stock_cmds"][0][: len(cmd)] == cmd
    stack.reset_for_tests()
    assert cli.main(["design", "--mode", "exact", "--pack", "2", *target, "-cn", "symmetry", "--dry-run"]) == 0
    io = capsys.readouterr()
    assert "WARNING: using --mode off without --pack" in io.err and json.loads(io.out)["mode"] == "off"
    stack.reset_for_tests()
    assert cli.main(["design", "--mode", "exact", *target, "--config-name", "base", "--dry-run"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["mode"] == "exact" and "--config-name" not in " ".join(out["driver_cmd"])
    for orphan in (["--config-name", "symmetry"], ["inference.num_designs=2"]):
        with pytest.raises(SystemExit):
            cli.main(orphan)
        assert "need a command" in capsys.readouterr().err
    stack.reset_for_tests()
    mixed = [
        "design", target[0], "--mode", "off", target[1], "--det", "0", "--dry-run", target[2], "+inference.extra=1",
        "~ppi.hotspot_res", target[3],
    ]
    assert cli.main(mixed) == 0
    cmd = json.loads(capsys.readouterr().out)["stock_cmds"][0]
    assert cmd[cmd.index("--") + 1 : cmd.index("--") + 7] == [
        target[0],
        target[1],
        target[2],
        "+inference.extra=1",
        "~ppi.hotspot_res",
        target[3],
    ]
    seen = {}
    from rfdiffusion1_opt import warm as _warm

    monkeypatch.setattr(
        _warm,
        "run",
        lambda mode, out_dir, overrides: seen.update(mode=mode, out_dir=out_dir, overrides=overrides)
        or {"status": "ok", "rc": 0},
    )
    assert cli.main(["warm", "x=1", "--mode", "exact", "--out_dir", "a=b", "y=2"]) == 0 and seen == {
        "mode": "exact",
        "out_dir": "a=b",
        "overrides": ["x=1", "y=2"],
    }
    capsys.readouterr()
    assert set(cli.VALUE_FLAGS) == {"--mode", "--pack", "--det", "--out_dir"}
    assert all(
        upstream_args.is_override(t)
        for t in ("k=v", "a.b=[1,2]", "+k=1", "++k=1", "~k", "~k=2", "inference.output_prefix=out/x")
    ) and not any(upstream_args.is_override(t) for t in ("--mode", "cases.json", "-cn", "exact"))


def test_cli_check_codes(monkeypatch, capsys):
    """Check that `check` exits 0 if the mode would activate, else 3 with NOT ACTIVE."""
    good_box(monkeypatch)
    assert cli.main(["check", "--mode", "exact", "--json"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert (
        rep["report"]["dry_run"]
        and rep["report"]["would_refuse"] == []
        and any(r["mode"] == "exact" for r in rep["mode_table"])
    )
    assert cli.main(["check", "--mode", "fast"]) == 0
    capsys.readouterr()
    assert cli.main(["check"]) == 0
    assert "[rfdiffusion1-opt] DRY-RUN mode=fast attach=driver tier=2 " in capsys.readouterr().err
    assert cli.main(["check", "--mode", "exact", "diffuser.partial_T=10", "potentials.guide_scale=2"]) == 0
    err = capsys.readouterr().err
    assert "[rfdiffusion1-opt] DRY-RUN mode=exact attach=driver tier=1 " in err and "NOT ACTIVE" not in err
    assert cli.main(["check", "--mode", "exact", "inference.symmetry=C3", "diffuser.partial_T=10"]) == 3
    err = capsys.readouterr().err
    assert err.strip() == (
        "[rfdiffusion1-opt] NOT ACTIVE: exact mode does not support symmetric oligomers [inference.symmetry=C3]. Use "
        "--mode off to run the original RFdiffusion."
    )
    assert (
        cli.main(["check", "--mode", "off", "inference.symmetry=C3", "diffuser.partial_T=10"]) == 0
        and "NOT ACTIVE" not in capsys.readouterr().err
    )
    with pytest.raises(SystemExit):
        cli.main(["check", "--mode", "exact", "--bogus", "x"])
    good_box(monkeypatch, gpu={"name": None, "mem_gib": None, "cc": None, "sm": None, "source": None})
    assert cli.main(["check", "--mode", "exact"]) == report.EXIT_NOT_ACTIVE == 3
    err = capsys.readouterr().err
    assert "[rfdiffusion1-opt] NOT ACTIVE:" in err and "no CUDA device" in err and report.NOT_ACTIVE_RE.search(err)
    assert not hasattr(cli.build_parser().parse_args(["check"]), "allow_partial")


def test_cli_design_refusal_code(monkeypatch, tmp_path):
    # A fake torch module makes the driver fail at import.
    (tmp_path / "torch.py").write_text("raise ImportError('torch')")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path), prepend=os.pathsep)
    good_box(monkeypatch)
    t = [
        f"inference.input_pdb={os.path.join(stack.kit_dir('fast_inference'), 'inputs_public', 'insulin_target.pdb')}",
        "contigmap.contigs=[A1-115/0 80-80]",
        f"inference.output_prefix={tmp_path / 'o' / 'des'}",
    ]
    assert cli.main(["design", "--mode", "fast", *t]) == 3
    assert cli.main(["design", "--mode", "exact", *t, "--dry-run"]) == 0


def test_module_entry_point(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))  # Hide nvidia-smi, so that check finds no GPU on any machine.
    env = dict(os.environ, PYTHONPATH=pkg_pythonpath())
    p = subprocess.run([sys.executable, "-m", "rfdiffusion1_opt", "--version"], env=env, capture_output=True, text=True)
    assert p.returncode == 0 and "rfdiffusion1_opt 0.7.3" in p.stdout
    p = subprocess.run(
        [sys.executable, "-m", "rfdiffusion1_opt", "check", "--mode", "fast"], env=env, capture_output=True, text=True
    )
    assert (
        p.returncode == 3
        and p.stderr.startswith("[rfdiffusion1-opt] NOT ACTIVE: ")
        and p.stderr.count("NOT ACTIVE") == 1
        and "(mode=fast)" in p.stderr
    )


def test_design_registers_the_exit_tally_in_its_own_process(tmp_path):
    """Check that the EXIT line is printed only by processes that run a design."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("RFD_", "RFDIFFUSION1", "WEIGHTS"))}
    env["PYTHONPATH"] = pkg_pythonpath()
    t = [
        f"inference.input_pdb={os.path.join(stack.kit_dir('fast_inference'), 'inputs_public', 'insulin_target.pdb')}",
        "contigmap.contigs=[A1-115/0 80-80]",
    ]
    env["RFD_ROOT"] = str(tmp_path / "no_checkout")
    r = subprocess.run(
        [
            sys.executable, "-m", "rfdiffusion1_opt", "design", "--mode", "exact", *t,
            f"inference.output_prefix={tmp_path / 'o' / 'des'}",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert (
        r.returncode == 3 and "[rfdiffusion1-opt] NOT ACTIVE:" in r.stderr and "[rfdiffusion1-opt] EXIT" not in r.stderr
    )
    r = subprocess.run(
        [
            sys.executable, "-m", "rfdiffusion1_opt", "design", "--mode", "fast",
            "inference.input_pdb=x.pdb", "contigmap.contigs=[8-8]",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert (
        r.returncode == 3
        and r.stderr.startswith("[rfdiffusion1-opt] NOT ACTIVE:")
        and "[rfdiffusion1-opt] EXIT" not in r.stderr
    )
    root = tmp_path / "rfd"
    (root / "scripts").mkdir(parents=True)
    (tmp_path / "w").mkdir()
    (root / "scripts" / "run_inference.py").write_text("import sys\nsys.exit(0)\n")
    env.update(RFD_ROOT=str(root), WEIGHTS=str(tmp_path / "w"))
    r = subprocess.run(
        [
            sys.executable, "-m", "rfdiffusion1_opt", "design", "--mode", "off", *t,
            f"inference.output_prefix={tmp_path / 'o2' / 'des'}", "inference.num_designs=1",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert (
        r.returncode == 0 and "[rfdiffusion1-opt] EXIT pid=" in r.stderr and "no optimized run was started" in r.stderr
    ), r.stderr[-600:]
    r = subprocess.run(
        [sys.executable, "-m", "rfdiffusion1_opt", "check", "--mode", "exact"], env=env, capture_output=True, text=True
    )
    assert "[rfdiffusion1-opt] EXIT" not in r.stderr


def test_cli_check_json_carries_the_contract_keys(monkeypatch, capsys):
    good_box(monkeypatch)
    assert cli.main(["check", "--mode", "exact", "--json"]) == 0
    io = capsys.readouterr()
    full = json.loads(io.out)
    rep = full["report"]
    for k in (
        "levers_planned", "levers_applied", "levers_fallback", "levers_unavailable", "partial", "env", "line", "gpu",
        "stack", "tools", "det", "core", "served",
    ):
        assert k in rep, k
    assert "pins" not in rep and "forced" not in rep
    assert rep["levers_applied"] == [] and rep["partial"] is False and rep["gpu"]["class"] == "H100" and rep["det"] == 0
    pins_lines = [l for l in io.err.splitlines() if l.startswith("[rfdiffusion1-opt] PINS ")]
    assert (
        set(full) == {"report", "pins", "mode_table"}
        and full["pins"]["pinned"] is True
        and full["pins"]["findings"] == []
        and full["pins"]["lines"] == pins_lines
    )
    assert pins_lines == [
        "[rfdiffusion1-opt] PINS upstream=https://github.com/RosettaCommons/RFdiffusion@86507b65 stack="
        + stack.pins()["pinned_stack"]["id"]
        + " pinned=True"
    ]
    assert (
        io.err.splitlines()[0].startswith("[rfdiffusion1-opt] DRY-RUN mode=exact attach=driver tier=1 ")
        and io.err.splitlines()[1] == pins_lines[0]
    )
    stack.reset_for_tests()
    good_box(monkeypatch, pins_bad=["rfdiffusion: 1 file(s) differ from the pinned commit"])
    assert cli.main(["check", "--mode", "exact", "--json"]) == 0
    io = capsys.readouterr()
    assert [l for l in io.err.splitlines() if " PINS " in l] == [
        (
            "[rfdiffusion1-opt] PINS upstream=https://github.com/RosettaCommons/RFdiffusion@86507b65 "
            f"stack={stack.pins()['pinned_stack']['id']} pinned=False"
        ),
        "[rfdiffusion1-opt] PINS warning: rfdiffusion: 1 file(s) differ from the pinned commit",
    ]
    assert json.loads(io.out)["pins"]["pinned"] is False and "NOT ACTIVE" not in io.err
    stack.reset_for_tests()
    assert cli.main(["check", "--mode", "off"]) == 0 and capsys.readouterr().err.count("[rfdiffusion1-opt] PINS ") == 2
    run_sh = [
        l
        for l in open(os.path.join(TREE, "run.sh"), encoding="utf-8").read().splitlines()
        if l.strip() and not l.lstrip().startswith("#")
    ]
    routes = run_sh[: next(i for i, l in enumerate(run_sh) if l.startswith("exec ")) + 1]
    assert not any("check_pins" in l for l in routes)
    assert any("stock/check_pins.py" in l for l in run_sh[len(routes) :])  # `run.sh install` calls check_pins.py.


def test_list_outputs_counts_the_requested_designs_at_each_prefix(tmp_path):
    out = tmp_path / "o"
    write_case_outputs(str(out), "case1", [0, 1], traj=True, seed=b"s")
    write_case_outputs(str(out), "case2", [5], traj=False)
    cases = [
        {"name": "case1", "num_designs": 2},
        {"name": "case2", "num_designs": 2, "startnum": 5},
        {"name": "missing", "num_designs": 1},
    ]
    lo = outputs.list_outputs(cases, str(out))
    assert (lo["n_pdb"], lo["n_trb"], lo["n_traj"], lo["expected"]) == (3, 3, 4, 5) and set(lo) == {
        "n_pdb",
        "n_trb",
        "n_traj",
        "expected",
        "cases",
    }
    c1 = lo["cases"]["case1"]
    assert c1 == {
        "prefix": str(out / "case1" / "des"),
        "indices": [0, 1],
        "n_pdb": 2,
        "n_trb": 2,
        "n_traj": 4,
        "designs": {
            "0": {"pdb": True, "trb": True, "traj": ["des_0_Xt-1_traj.pdb", "des_0_pX0_traj.pdb"]},
            "1": {"pdb": True, "trb": True, "traj": ["des_1_Xt-1_traj.pdb", "des_1_pX0_traj.pdb"]},
        },
    }
    assert (
        lo["cases"]["case2"]["designs"]
        == {"5": {"pdb": True, "trb": True, "traj": []}, "6": {"pdb": False, "trb": False, "traj": []}}
        and lo["cases"]["case2"]["n_pdb"] == 1
    )
    assert lo["cases"]["missing"] == {
        "prefix": str(out / "missing" / "des"),
        "indices": [0],
        "designs": {"0": {"pdb": False, "trb": False, "traj": []}},
        "n_pdb": 0,
        "n_trb": 0,
        "n_traj": 0,
    }
    write_case_outputs(str(out), "case1", [7], traj=True)
    assert outputs.list_outputs(cases[:1], str(out))["n_pdb"] == 2
    h = {"name": "binder", "num_designs": 2, "startnum": 3, "prefix": str(tmp_path / "run" / "samples" / "binder")}
    write_case_outputs("", "", [3, 4], traj=True, prefix=h["prefix"])
    lh = outputs.list_outputs([h], str(tmp_path / "anywhere"))
    assert (
        lh["n_pdb"] == 2
        and lh["n_traj"] == 4
        and lh["cases"]["binder"]["prefix"] == h["prefix"]
        and lh["cases"]["binder"]["designs"]["3"]["traj"] == ["binder_3_Xt-1_traj.pdb", "binder_3_pX0_traj.pdb"]
    )
    assert sorted(os.listdir(tmp_path / "run" / "samples")) == [
        "binder_3.pdb",
        "binder_3.trb",
        "binder_4.pdb",
        "binder_4.trb",
        "traj",
    ]
    assert (
        outputs.case_prefix(h, "/x") == h["prefix"]
        and outputs.case_prefix({"name": "c"}, str(out)) == str(out / "c" / "des")
        and outputs.case_indices(h) == [3, 4]
    )


def test_archive_member_count_matches_the_recipe():
    pins = json.load(open(os.path.join(TREE, "stock", "PINS.json")))
    with tarfile.open(os.path.join(TREE, "stock", "rfdiffusion-86507b65.tar.gz")) as tf:
        members = [m for m in tf if m.isfile()]
    assert len(members) == pins["archive_recipe"]["members"] == 75


def test_check_pins_pristine_and_patched(tmp_path):
    with tarfile.open(os.path.join(TREE, "stock", "rfdiffusion-86507b65.tar.gz")) as tf:
        tf.extractall(tmp_path)
    root = tmp_path / "rfdiffusion-86507b65"
    cp = os.path.join(TREE, "stock", "check_pins.py")
    p = subprocess.run(
        [sys.executable, "-I", cp, "--no-stack", "--rfd-root", str(root)], capture_output=True, text=True
    )
    assert p.returncode == 0 and "OK (found at" in p.stdout and "75 files match" in p.stdout
    with open(root / "rfdiffusion" / "util_module.py", "a") as fh:
        fh.write("\n# patched\n")
    p = subprocess.run(
        [sys.executable, "-I", cp, "--no-stack", "--rfd-root", str(root)], capture_output=True, text=True
    )
    assert (
        p.returncode == 3
        and "differ from the supported commit" in p.stderr
        and "rfdiffusion/util_module.py" in p.stderr
    )
    os.remove(root / "scripts" / "run_inference.py")
    p = subprocess.run(
        [sys.executable, "-I", cp, "--no-stack", "--rfd-root", str(root)], capture_output=True, text=True
    )
    assert p.returncode == 3 and "missing" in p.stderr
    p = subprocess.run(
        [sys.executable, "-I", cp, "--no-stack", "--rfd-root", str(tmp_path / "nowhere")],
        capture_output=True,
        text=True,
    )
    assert p.returncode == 3 and "not found. Set RFD_ROOT" in p.stderr


def _check_pins_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("check_pins_under_test", os.path.join(TREE, "stock", "check_pins.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_check_pins_stack_check(monkeypatch, tmp_path):
    """Test the torch and dgl version check in check_pins.py."""
    cp = _check_pins_module()
    with tarfile.open(os.path.join(TREE, "stock", "rfdiffusion-86507b65.tar.gz")) as tf:
        tf.extractall(tmp_path)
    root = str(tmp_path / "rfdiffusion-86507b65")
    pins = json.load(open(os.path.join(TREE, "stock", "PINS.json")))
    want = {k: v for k, v in pins["pinned_stack"]["stack_check"].items() if k != "note"}
    assert (
        set(want) == {"torch", "dgl"}
        and want["torch"] == pins["pinned_stack"]["torch"]
        and want["dgl"] == pins["pinned_stack"]["dgl"]
    )
    monkeypatch.setattr(cp.md, "version", lambda name: {"torch": "2.4.0+cu121", "dgl": want["dgl"]}[name])
    bad, detail = cp.check(pins, root, stack=True)
    assert bad == [] and all(d["ok"] for d in detail["stack"].values())
    monkeypatch.setattr(cp.md, "version", lambda name: {"torch": "2.5.1", "dgl": want["dgl"]}[name])
    bad, detail = cp.check(pins, root, stack=True)
    assert (
        any("torch" in b and "2.5.1" in b for b in bad)
        and not detail["stack"]["torch"]["ok"]
        and detail["stack"]["dgl"]["ok"]
    )

    def missing(name):
        raise cp.md.PackageNotFoundError(name)

    monkeypatch.setattr(cp.md, "version", missing)
    bad, detail = cp.check(pins, root, stack=True)
    assert any("torch" in b for b in bad) and any("dgl" in b for b in bad)
    bad, _ = cp.check(pins, root, stack=False)
    assert bad == []


def test_pins_json_values():
    pins = json.load(open(os.path.join(TREE, "stock", "PINS.json")))
    up = pins["upstream"]["rfdiffusion"]
    assert up["commit"] == "86507b6538f51fce57b5a72477165f03999ed7ae" and up["tag"] is None and up["version"] == "1.1.0"
    assert (
        pins["weights"]["Complex_base_ckpt.pt"]["sha256"]
        == "76e4e260aefee3b582bd76b77ab95d2592e64f00c51bf344968ab9239f3250bc"
    )
    assert pins["pinned_stack"]["torch"] == "2.4.0" and set(pins["pinned_stack"]["stack_check"]) == {"torch", "dgl"}
    assert pins["weights"]["checkpoint"] == "Complex_base_ckpt.pt" and pins["weights"]["Complex_base_ckpt.pt"][
        "role"
    ].startswith("the pinned checkpoint")
    from rfdiffusion1_opt import manifest

    se = pins["stock_environment"]
    assert se["must_be_absent_prefixes"] == [
        "RFD_FG_",
        "RFD_PDBIO",
        "RFD_PREP",
        "RFD_SE3FAST",
        "RFD_TRITON_LN",
        "RFDIFFUSION1_",
        "ALLOW_ANY_GPU",
    ]
    assert set(stack.DROP_ENV_NAMES) >= {"NVIDIA_TF32_OVERRIDE", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"}
    assert "extra_for_exact" not in pins["pinned_stack"]
    assert se["allowed_exceptions"] == ["RFD_ROOT", "WEIGHTS"]
    for name in ("Complex_base_ckpt.pt", "Base_ckpt.pt"):
        w = pins["weights"][name]
        assert w["url_kit_installer"].startswith("https://files.ipd.uw.edu/pub/RFdiffusion/") and w[
            "url_kit_installer"
        ].endswith("/" + name)
        assert isinstance(w["size_bytes"], int) and len(w["sha256"]) == 64 and int(w["sha256"], 16) >= 0
    yaml = open(os.path.join(TREE, "stock", "src", "config", "inference", "base.yaml")).read().splitlines()
    for key, line in pins["cli_defaults"]["lines"].items():
        assert yaml[line - 1].strip().startswith(key.split(".")[-1] + ":"), (key, yaml[line - 1])


def test_no_compiled_bytecode_under_opt_forward():
    for root, dns, files in os.walk(os.path.join(TREE, "opt", "forward")):
        assert "__pycache__" not in dns, root
        assert not any(f.endswith((".pyc", ".pyo")) for f in files), (root, files)


def test_run_sh_usage_names_the_parsers_flags():
    import re
    from rfdiffusion1_opt import cli

    usage = {}
    for line in open(os.path.join(TREE, "run.sh"), encoding="utf-8"):
        m = re.match(r"#   run\.sh (\w+) (.*)", line)
        if m:
            usage[m.group(1)] = set(re.findall(r"--[a-z][a-z0-9_-]*", m.group(2)))
    ap = cli.build_parser()
    subs = next(a for a in ap._actions if isinstance(a, argparse._SubParsersAction)).choices
    assert set(subs) == set(cli.VERBS) and set(usage) == set(subs) | {"install"}
    assert usage.pop("install") == {"--weights"}
    wrapper_only = {"--config"}
    for verb, sp in subs.items():
        parser_flags = {
            o
            for a in sp._actions
            if a.help != argparse.SUPPRESS
            for o in a.option_strings
            if o.startswith("--") and o != "--help"
        }
        assert usage[verb] - wrapper_only == parser_flags, (
            verb,
            sorted(usage[verb] - wrapper_only - parser_flags),
            sorted(parser_flags - usage[verb]),
        )


def test_exit_codes_have_one_home():
    assert (report.EXIT_OK, report.EXIT_FAIL, report.EXIT_USAGE, report.EXIT_NOT_ACTIVE) == (0, 1, 2, 3)
    for mod in (cli, design, serve):
        assert (mod.EXIT_OK, mod.EXIT_FAIL, mod.EXIT_USAGE, mod.EXIT_NOT_ACTIVE) == (0, 1, 2, 3)
        assert mod.EXIT_NOT_ACTIVE is report.EXIT_NOT_ACTIVE
    assert stock_cli.EXIT_NOT_STOCK == report.EXIT_NOT_ACTIVE
    assert _autoload.EXIT_NOT_ACTIVE == report.EXIT_NOT_ACTIVE
    assert _autoload.TAG == report.TAG
    from opt_core import report as core_report, stock_proof as core_stock_proof

    assert (core_report.EXIT_OK, core_report.EXIT_FAIL, core_report.EXIT_USAGE, core_report.EXIT_NOT_ACTIVE) == (
        report.EXIT_OK,
        report.EXIT_FAIL,
        report.EXIT_USAGE,
        report.EXIT_NOT_ACTIVE,
    )
    assert core_stock_proof.EXIT_NOT_STOCK == stock_cli.EXIT_NOT_STOCK
    assert core_report.prefix(report.TAG) == report.PREFIX
    for src in (open(design.__file__).read(), open(serve.__file__).read(), open(cli.__file__).read()):
        assert "EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_NOT_ACTIVE = " not in src


def test_not_active_line_is_the_one_refusal_form():
    assert report.not_active_line("x") == f"{P} NOT ACTIVE: x"
    assert (
        report.NOT_ACTIVE_RE.match(report.not_active_line("mode exact cannot attach")).group("reason")
        == "mode exact cannot attach"
    )
    assert (
        report.activation_line({"active": False, "reason": "no CUDA device", "mode": "exact"})
        == f"{P} NOT ACTIVE: no CUDA device (mode=exact)"
    )


def test_partial_lines_lock_the_family_grammar():
    line = report.not_active_partial_line(["P", "E_einsum", "W1"], "the log does not show P, E_einsum, W1")
    assert (
        line
        == f"{P} NOT ACTIVE: some optimizations did not run as expected (the log does not show P, E_einsum, W1). The "
        "designs were kept, but check opt_manifest.json before using them."
    )
    m = report.NOT_ACTIVE_PARTIAL_RE.match(line)
    assert m and m.group("detail").endswith("P, E_einsum, W1")
    from opt_core import report as core_report

    assert report.not_active_line("x") == core_report.not_active_line(report.TAG, "x")
    assert report.partial_detail([], "forbidden lines 2") == "forbidden lines 2"
    assert report.NOT_ACTIVE_RE.match(line)
    for gone in (
        "ENV_ALLOW_PARTIAL",
        "ALLOW_PARTIAL_DOC",
        "allow_partial_env",
        "partial_allowed_line",
        "PARTIAL_ALLOWED_FMT",
        "PARTIAL_ALLOWED_RE",
    ):
        assert not hasattr(report, gone), gone


def test_no_partial_opt_out():
    """Check that the CLI and API offer no `--allow-partial` option."""
    import inspect
    from rfdiffusion1_opt import design, serve, warm

    for verb, args in (
        ("design", ["inference.input_pdb=x.pdb"]),
        ("design", ["--pack", "2", "inference.input_pdb=x.pdb"]),
        ("warm", ["--out_dir", "o"]),
    ):
        with pytest.raises(SystemExit) as ex:
            cli.build_parser().parse_args([verb] + args + ["--allow-partial"])
        assert ex.value.code == 2, verb
    for fn in (design.run, serve.run, warm.run, report.verdict):
        assert "allow_partial" not in inspect.signature(fn).parameters, fn
    assert any("RFDIFFUSION1_OPT_ALLOW_PARTIAL".startswith(p) for p in stack.DROP_ENV_PREFIXES) and not hasattr(
        cli, "_allow_partial"
    )


def test_verdict_precedence():
    ok = report.verdict(n_pdb=4, expected=4)
    assert (ok["status"], ok["exit_code"], ok["reason"], ok["partial"], ok["incomplete"]) == ("ok", 0, None, [], None)
    p = report.verdict(partial=["W1"], partial_reason="worker w0: x", n_pdb=4, expected=4)
    assert (p["status"], p["exit_code"], p["reason"]) == ("partial", 3, "worker w0: x") and "allow_partial" not in p
    inc = report.verdict(partial=["W1"], partial_reason="x", n_pdb=3, expected=4)
    assert (inc["status"], inc["exit_code"], inc["incomplete"], inc["partial"]) == ("incomplete", 1, "3/4", ["W1"])
    f = report.verdict(failed="worker w0: rc=7", partial=["W1"], n_pdb=0, expected=4)
    assert (f["status"], f["exit_code"], f["reason"], f["partial"], f["incomplete"]) == (
        "failed",
        1,
        "worker w0: rc=7",
        ["W1"],
        "0/4",
    )
    na = report.verdict(
        not_active="case c: the stock process's environment proof is not ok", failed="rc 1", n_pdb=0, expected=2
    )
    assert (na["status"], na["exit_code"]) == ("failed", 3)
    assert report.verdict(partial=[], partial_reason="forbidden lines 1", n_pdb=1, expected=1)["exit_code"] == 3


def test_emit_verdict_prints_the_one_line_per_status(capsys):
    report.emit_verdict(report.verdict(partial=["W1"], partial_reason="w0: x", n_pdb=1, expected=1))
    report.emit_verdict(report.verdict(partial=["W1"], partial_reason="w0: x", n_pdb=0, expected=1))
    report.emit_verdict(report.verdict(n_pdb=1, expected=1))
    lines = capsys.readouterr().err.splitlines()
    assert lines == [
        (
            f"{P} NOT ACTIVE: some optimizations did not run as expected (w0: x). The designs were kept, but check "
            "opt_manifest.json before using them."
        ),
        (
            f"{P} PARTIAL: some optimizations did not run as expected (w0: x). Run status: incomplete (only 0/1 "
            "designs were written), exit code 1."
        ),
    ]


def test_numerics_lines(tmp_path):
    import json as _json
    from rfdiffusion1_opt.modes import numerics

    p = tmp_path / "t_timings.json"
    prec = {"param_dtype": "torch.float32", "allow_tf32_matmul": False, "cudnn_tf32": False, "autocast_enabled": False}
    p.write_text(_json.dumps([{"case": "a", "precision": prec}, {"case": "b", "precision": prec}]))
    rec = report.numerics_from_timings(str(p))
    assert rec == prec
    assert (
        report.numerics_line("t", rec, numerics("exact", rec))
        == f"{P} NUMERICS pass=t numerics=fp32_strict numerics_source=torch matmul=highest matmul_tf32=off "
        "cudnn_tf32=off autocast=none"
    )
    bad = dict(prec, cudnn_tf32=True)
    assert report.numerics_line("t", bad, numerics("exact", bad)).endswith(
        "cudnn_tf32=on autocast=none numerics_mismatch=cudnn_tf32"
    )
    p.write_text("{")
    assert "numerics_source=unreadable" in report.numerics_line("t", report.numerics_from_timings(str(p)), None)
    assert "error" in report.numerics_from_timings(str(tmp_path / "absent.json"))
