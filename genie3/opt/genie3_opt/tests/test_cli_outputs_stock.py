"""Tests for CLI subcommands, exit codes and end-to-end runs in mode `off`."""

import json
import re
import os
import subprocess
import sys

from genie3_opt import cli, design, modes, report, stack
from genie3_opt.tests import _stubs


def test_stock_arm_runs_the_stock_caller_with_a_proof(tmp_path, monkeypatch, capsys):
    b = _stubs.box(str(tmp_path), monkeypatch)
    monkeypatch.setenv("GENIE3_OPT", "off")
    monkeypatch.setenv("NVIDIA_TF32_OVERRIDE", "0")
    out = str(tmp_path / "stock")
    rc, man = design.run(_stubs.request(str(tmp_path), n_sample=2), out, "off", tag="s1")
    assert rc == 0 and man["status"] == "ok", man
    st = man["stock"]
    assert (
        st["rc"] == 0
        and st["cwd"] == b["root"]
        and st["env_stripped"] == ["GENIE3_OPT", "GENIE3_OPT_HOME", "NVIDIA_TF32_OVERRIDE"]
    )
    assert st["cmd"][1:4] == ["-s", "-m", "genie3_opt.stock_cli"] and _stubs.final(st["cmd"])[-4:] == [
        "-c",
        os.path.join(out, "request.yaml"),
        "--log-dir",
        os.path.join(out, "logs"),
    ]
    p = st["proof"]
    assert (
        p["ok"]
        and p["forbidden_env_present"] == []
        and p["kit_modules_loaded"] == []
        and p["kit_dirs_on_sys_path"] == []
        and not p["autoload_armed"]
    )
    assert p["torch_imported"] is False and p["genie3_imported"] is False
    assert (
        p["pins_check"]["bad"] == []
        and p["pins_check"]["detail"]["checkout"]["pinned"] is True
        and p["pins_check"]["detail"]["checkout"]["files_checked"] >= 150
    )
    assert man["outputs"]["n_pdb"] == 2 and os.path.isfile(os.path.join(out, "generation_stats", "main_rank_0.json"))
    assert os.path.isfile(os.path.join(out, "stock_env_proof.json")) and os.path.isfile(os.path.join(out, "stock.log"))
    err = capsys.readouterr().err
    assert "[genie3-opt] ACTIVE mode=off attach=stock-cli" in err and "[genie3-opt] ready mode=off t=" in err
    assert "[genie3-opt] EVIDENCE" not in err


def test_a_patched_checkout_runs_and_the_pins_report_names_it(tmp_path, monkeypatch, capsys):
    """Check that modified upstream files are reported but do not block the run."""
    b = _stubs.box(str(tmp_path), monkeypatch)
    open(os.path.join(b["root"], "src", "genie3", "generation", "utils", "encode_utils.py"), "a").write("# patched\n")
    rc, man = design.run(_stubs.request(str(tmp_path)), str(tmp_path / "o"), "off")
    assert rc == 0 and man["status"] == "ok", man
    assert (
        any("encode_utils.py" in x for x in man["activation"]["pins"]["bad"])
        and man["stock"]["proof"]["ok"]
        and man["stock"]["proof"]["pins_check"]["detail"]["checkout"]["pinned"] is False
    )
    err = capsys.readouterr().err
    assert (
        "[genie3-opt] NOTE genie3: 1 file(s) in " in err
        and "encode_utils.py" in err
        and "pinned=False" in err
        and "NOT STOCK" not in err
    )
    stack.reset_for_tests()
    rc, man = design.run(_stubs.request(str(tmp_path), name="k.yaml"), str(tmp_path / "k"), "exact")
    assert rc == 0 and man["activation"]["pins"]["bad"], man


def test_stock_cli_module_refuses_when_forbidden(tmp_path, monkeypatch):
    b = _stubs.box(str(tmp_path), monkeypatch)
    proof = str(tmp_path / "p.json")
    env = dict({k: v for k, v in os.environ.items() if k != "GENIE3_OPT_HOME"}, GENIE3_OPT="exact")
    r = subprocess.run(
        [
            sys.executable, "-s", "-m", "genie3_opt.stock_cli", "--proof-json", proof,
            "--env-absent", "GENIE3_OPT,GENIE3_,CUDA_MPS_", "--allowed", "GENIE3_ROOT,GENIE3_WEIGHTS", "--kit-dirs", "",
            "--genie3-root", b["root"], "--", "generate", "-c", "x.yaml",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert r.returncode == 3 and "NOT STOCK" in r.stderr
    assert json.load(open(proof))["forbidden_env_present"] == ["GENIE3_OPT"]


def test_cli_check_exit_codes(tmp_path, monkeypatch, capsys):
    _stubs.box(str(tmp_path), monkeypatch)
    assert cli.main(["check", "--mode", "exact"]) == 0
    assert "would_activate=True" in capsys.readouterr().out
    assert cli.main(["check", "--mode", "exact", "--json"]) == 0
    j = json.loads(capsys.readouterr().out)
    assert (
        j["would_activate"]
        and j["default_mode"] == "fast" == modes.DEFAULT_MODE
        and [r["mode"] for r in j["mode_table"]][:3] == ["off", "exact", "fast"]
    )
    assert cli.main(["check", "--mode", "nope"]) == 3
    assert cli.main([]) == 2


def test_cli_design(tmp_path, monkeypatch, capsys):
    _stubs.box(str(tmp_path), monkeypatch)
    req = _stubs.request(str(tmp_path), n_sample=2)
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    assert cli.main(["design", "--mode", "off", "--input", req, "--out_dir", a]) == 0
    stack.reset_for_tests()
    assert cli.main(["design", "--mode", "exact", "--input", req, "--out_dir", b]) == 0
    capsys.readouterr()
    stack.reset_for_tests()
    assert cli.main(["design", "--mode", "exact", "-c", req, "--out_dir", str(tmp_path / "c")]) == 0
    stack.reset_for_tests()
    assert (
        cli.main(
            [
                "design", "--mode", "off", "--out_dir", str(tmp_path / "cc"), "--config", req,
                "--log-dir", str(tmp_path / "cclogs"),
            ]
        )
        == 0
    )
    assert json.load(open(tmp_path / "cc" / "stub_argv.json"))[-2:] == ["--log-dir", str(tmp_path / "cclogs")]
    assert json.load(open(tmp_path / "c" / "opt_manifest.json"))["batch_size"] == 1
    stack.reset_for_tests()
    req_out = _stubs.request(str(tmp_path), n_sample=2, name="own.yaml", rootdir=str(tmp_path / "own_rootdir"))
    assert cli.main(["design", "--mode", "exact", "--input", req_out]) == 0
    m = json.load(open(tmp_path / "own_rootdir" / "opt_manifest.json"))
    assert m["status"] == "ok" and m["outputs"]["n_pdb"] == 2 and "paths.rootdir" not in m["request"]["composed"]
    for bad in (
        ["design", "--mode", "exact", "--input", req, "--out_dir", "x", "--batch", "2"],
        ["design", "--mode", "fast", "--input", req, "--out_dir", "x", "--precision", "fp32"],
        ["design", "--mode", "fast", "--input", req, "--out_dir", "x", "--trimul", "stock"],
        ["check", "--mode", "fast", "--trimul", "stock"],
        ["design", "--mode", "exact", "--input", req, "--out_dir", "x", "--dry-run"],
        ["design", "--mode", "exact", "--input", req, "--out_dir", "x", "--allow-partial"],
    ):
        try:
            cli.main(bad)
        except SystemExit as e:
            assert e.code == 2, bad
        else:
            raise AssertionError(bad)
    stack.reset_for_tests()
    capsys.readouterr()
    assert (
        cli.main(["design", "--mode", "exact", "--input", req, "--out_dir", str(tmp_path / "xb"), "--batch_size", "4"])
        == 0
    )
    mb = json.load(open(tmp_path / "xb" / "opt_manifest.json"))
    assert (
        mb["batch_size"] == 4
        and mb["flags"][:2] == ["--batch-size", "4"]
        and mb["request"]["composed"]["generation.dataset.batch_size"] == 4
    )
    assert (
        "--batch-size 4 " in [l for l in capsys.readouterr().err.splitlines() if l.startswith("[genie3-opt] ACTIVE")][0]
    )
    stack.reset_for_tests()
    assert (
        cli.main(["design", "--mode", "off", "--input", req, "--out_dir", str(tmp_path / "xo"), "--batch_size", "4"])
        == 0
    )
    assert (
        json.load(open(tmp_path / "xo" / "opt_manifest.json"))["batch_size"] == 4
        and "batch_size: 4" in open(tmp_path / "xo" / "request.yaml", encoding="utf-8").read()
    )
    stack.reset_for_tests()
    capsys.readouterr()
    assert cli.main(
        ["design", "--mode", "exact", "--input", req, "--out_dir", str(tmp_path / "xz"), "--batch_size", "0"]
    ) == 3 and not os.path.exists(tmp_path / "xz")
    assert "[genie3-opt] NOT ACTIVE: --batch_size must be at least 1. Got 0." in capsys.readouterr().err


def test_upstream_generate_flags_pass_through_to_the_stock_child(tmp_path, monkeypatch, capsys):
    _stubs.box(str(tmp_path), monkeypatch)
    req = _stubs.request(str(tmp_path), n_sample=2)
    out, logs = str(tmp_path / "s"), str(tmp_path / "mylogs")
    assert (
        cli.main(
            [
                "design", "--mode", "off", "--input", req, "--out_dir", out, "--verbose", "--log-dir", logs,
                "--num-devices", "1", "--shard-id", "0", "--num-shards", "1",
            ]
        )
        == 0
    )
    argv = json.load(open(os.path.join(out, "stub_argv.json")))
    assert _stubs.final(argv) == [
        "generate", "-c", os.path.join(out, "request.yaml"), "--verbose", "--log-dir", logs, "--num-devices", "1",
        "--shard-id", "0", "--num-shards", "1",
    ], argv
    m = json.load(open(os.path.join(out, "opt_manifest.json")))
    assert (
        m["stock_flags"] == argv[3:]
        and "declined" not in m
        and m["shard"] is None
        and os.path.isdir(logs)
        and not os.path.exists(os.path.join(out, "logs"))
    )
    stack.reset_for_tests()
    out2 = str(tmp_path / "s2")
    assert cli.main(["design", "--mode", "off", "--input", req, "--out_dir", out2]) == 0
    assert _stubs.final(json.load(open(os.path.join(out2, "stub_argv.json")))) == [
        "generate",
        "-c",
        os.path.join(out2, "request.yaml"),
        "--log-dir",
        os.path.join(out2, "logs"),
    ]


def test_a_request_the_kit_line_does_not_compute_is_refused_by_name_before_anything_runs(tmp_path, monkeypatch, capsys):
    """Check that a non-integer `num_devices` is rejected with code 3, except in mode `off`."""
    _stubs.box(str(tmp_path), monkeypatch)
    for extra, name in (
        ({"runtime.num_devices": 2.5}, "num-devices=2.5"),
        ({"runtime.num_devices": "all"}, "num-devices='all'"),
    ):
        stack.reset_for_tests()
        req = _stubs.request(str(tmp_path), name=name.replace(".", "_") + ".yaml", extra=extra)
        o = str(tmp_path / name.replace(".", "_").replace("=", "_"))
        rc, man = design.run(req, o, "fast")
        assert (
            rc == 3
            and man["status"] == "refused"
            and man["refused_features"] == [name]
            and man["mode"] == "fast"
            and not os.path.exists(o)
        ), (name, man)
        e = capsys.readouterr().err
        assert (
            f"[genie3-opt] NOT ACTIVE: fast mode doesn't support {name}: " in e
            and "DECLINED" not in e
            and "] ACTIVE mode=" not in e
        ), (name, e[-800:])
        stack.reset_for_tests()
        rc, man = design.run(req, o, "off")
        assert rc == 0 and man["mode"] == "off" and man["status"] == "ok", (name, man.get("status"), man.get("reason"))
        capsys.readouterr()
    assert (
        design.kit_refusals({"generation": {"dataset": {}}}) == []
        and design.kit_refusals({"generation": {"dataset": {}}}, num_devices=1) == []
        and design.kit_refusals({"runtime": {"num_devices": 1}}) == []
    )
    stack.reset_for_tests()
    rc, man = design.run(
        _stubs.request(str(tmp_path), name="pseq.yaml", extra={"generation.sampler.sampler.predict_sequence": True}),
        str(tmp_path / "pseq"),
        "exact",
    )
    assert (
        rc == 0
        and man["mode"] == "exact"
        and man["status"] == "ok"
        and man["request"]["sampler"]["sampler"]["predict_sequence"] is True
    ), man
    assert not hasattr(design, "kit_declines") and not hasattr(report, "declined_line")


def test_beam_search_and_side_chains_run_as_off_with_a_warning(tmp_path, monkeypatch, capsys):
    box = _stubs.box(str(tmp_path), monkeypatch)
    monkeypatch.delenv("MODEL_OPT_VERBOSE")
    monkeypatch.setattr(design.one_gpu, "__file__", box["bin"] + "/genie3")
    for k, (extra, why) in enumerate(
        [
            ({"generation.inference.search": {"name": "beam", "width": 2}}, "beam search"),
            ({"generation.sampler.sampler.predict_sidechain": True}, "predict_sidechain"),
        ]
    ):
        stack.reset_for_tests()
        rc, man = design.run(
            _stubs.request(str(tmp_path), name=f"{k}.yaml", extra=extra), str(tmp_path / f"out{k}"), "fast"
        )
        assert (rc, man["status"], man["mode"], man["instead_of"]) == (0, "ok", "off", {"mode": "fast", "why": [why]})
        assert "driver_pass" not in man and man["stock"]["cmd"][-2:] == ["--num-devices", "1"]
        assert (
            f"WARNING: SPEED-UP OFF: This run uses off mode, which is much slower than fast, because of {why}."
            in capsys.readouterr().err
        )


def test_several_gpus_run_as_off_with_a_warning(tmp_path, monkeypatch, capsys):
    _stubs.box(str(tmp_path), monkeypatch)
    monkeypatch.delenv("MODEL_OPT_VERBOSE")
    for k, (extra, flag) in enumerate(
        [({}, 2), ({"runtime.num_devices": 2}, None), ({"runtime.num_devices": "2"}, None)]
    ):
        stack.reset_for_tests()
        rc, man = design.run(
            _stubs.request(str(tmp_path), name=f"{k}.yaml", extra=extra),
            str(tmp_path / f"out{k}"),
            "exact",
            num_devices=flag,
        )
        assert (rc, man["status"], man["mode"], man["instead_of"]) == (
            0,
            "ok",
            "off",
            {"mode": "exact", "why": ["num-devices=2"]},
        )
        assert man["stock"]["proof"]["ok"] and man["stock"]["flags"] == (["--num-devices", "2"] if flag else [])
        assert (
            "WARNING: SPEED-UP OFF: This run uses off mode, which is much slower than exact, because of num-devices=2."
            in capsys.readouterr().err
        )
    for seed in None, 1:
        design.run(_stubs.request(str(tmp_path)), str(tmp_path / f"seed{seed}"), "exact", num_devices=2, seed=seed)
        assert ("can make the same designs on every GPU" in capsys.readouterr().err) == (seed is not None)
    rc, man = design.run(
        _stubs.request(str(tmp_path), name="one.yaml", extra={"runtime.num_devices": 2}),
        str(tmp_path / "one"),
        "exact",
        num_devices=1,
    )
    assert (rc, man["mode"]) == (0, "exact")  # `--num-devices` overrides `runtime.num_devices` in the config.


def test_dataset_shards_run_on_every_mode(tmp_path, monkeypatch, capsys):
    _stubs.box(str(tmp_path), monkeypatch)
    req = _stubs.request(str(tmp_path), n_sample=4)
    out = str(tmp_path / "k1")
    rc, man = design.run(req, out, "exact", num_shards=2, shard_id=1)
    err = capsys.readouterr().err
    assert (
        rc == 0
        and man["mode"] == "exact"
        and man["status"] == "ok"
        and man["shard"] == "1/2"
        and man["request"]["shard"] == "1/2"
    ), (man.get("status"), man.get("reason"), err[-1500:])
    assert (
        man["request"]["designs_expected"] == 2
        and man["request"]["names_expected"] == {"04_pdl1": ["04_pdl1_2", "04_pdl1_3"]}
        and man["request"]["design_indices"] == [2, 4]
    )
    assert (
        man["outputs"]["n_pdb"] == 2
        and sorted(os.listdir(os.path.join(out, "04_pdl1", "pdbs"))) == ["04_pdl1_2.pdb", "04_pdl1_3.pdb"]
        and "incomplete" not in man
    )
    T = json.load(open(os.path.join(out, "timings.json")))
    assert (
        T["argv"][-4:] == ["--shard-id", "1", "--num-shards", "2"] and man["driver_pass"]["evidence"]["missing"] == []
    )
    run_line = [l for l in err.splitlines() if l.startswith("[genie3-opt] RUN mode=exact")][0]
    assert run_line.endswith(" shard=1/2") and " designs=2 " in run_line, run_line
    assert man["shard_markers"] == [
        os.path.join(out, "04_pdl1", ".shard_markers", "generate_shard_1_of_2.done")
    ] and os.path.isfile(man["shard_markers"][0])
    stack.reset_for_tests()
    out5 = str(tmp_path / "k5")
    # ceil(4 / 8) = 1 design per shard, so shards 4 to 7 get none.
    rc, man = design.run(req, out5, "fast", num_shards=8, shard_id=5)
    assert (
        rc == 0
        and man["status"] == "ok"
        and man["shard"] == "5/8"
        and man["request"]["designs_expected"] == 0
        and man["outputs"]["n_pdb"] == 0
        and "driver_pass" not in man
    ), man
    assert (
        man["shard_markers"] == [os.path.join(out5, ".shard_markers", "generate_shard_5_of_8.done")]
        and os.path.isfile(man["shard_markers"][0])
        and not os.path.exists(os.path.join(out5, "timings.json"))
    )
    assert (
        "[genie3-opt] NOTE Shard 5/8 has no designs to generate (n_sample=4 split into 8 shards). Marking it complete."
        in capsys.readouterr().err
    )
    stack.reset_for_tests()
    rc, man = design.run(req, str(tmp_path / "kx"), "exact", num_shards=2, shard_id=2)
    assert (
        rc == 3
        and man["status"] == "refused"
        and "--shard-id 2 --num-shards 2" in man["reason"]
        and not os.path.exists(str(tmp_path / "kx"))
    )
    assert (
        "[genie3-opt] NOT ACTIVE: --shard-id 2 --num-shards 2: --shard-id must be at least 0 and less than --num-shards"
        in capsys.readouterr().err
    )
    stack.reset_for_tests()  # Rerunning a completed shard is skipped, as in upstream.
    t_first = os.path.getmtime(os.path.join(out, "timings.json"))
    rc, man = design.run(req, out, "exact", num_shards=2, shard_id=1)
    err = capsys.readouterr().err
    assert (
        rc == 0
        and man["status"] == "skipped"
        and man["skipped"] == "shard already complete (marker)"
        and "driver_pass" not in man
        and man["outputs"]["n_pdb"] == 2
    ), man
    assert (
        man["shard_markers"] == [os.path.join(out, "04_pdl1", ".shard_markers", "generate_shard_1_of_2.done")]
        and os.path.getmtime(os.path.join(out, "timings.json")) == t_first
    )
    assert (
        "[genie3-opt] NOTE Skipping shard 1/2, which is already complete" in err
        and "To rerun it, delete " in err
        and "] RUN mode=" not in err
        and "] EVIDENCE " not in err
    ), err[-800:]
    stack.reset_for_tests()
    outo = str(tmp_path / "ko")
    rc, man = design.run(req, outo, "off", num_shards=2, shard_id=0)
    assert (
        rc == 0
        and man["mode"] == "off"
        and man["status"] == "ok"
        and man["shard"] == "0/2"
        and man["stock"]["flags"] == ["--shard-id", "0", "--num-shards", "2"]
    ), man
    assert (
        man["request"]["names_expected"] == {"04_pdl1": ["04_pdl1_0", "04_pdl1_1"]}
        and man["outputs"]["n_pdb"] == 2
        and "shard_markers" not in man
    )
    assert sorted(os.listdir(os.path.join(outo, "04_pdl1", "pdbs"))) == [
        "04_pdl1_0.pdb",
        "04_pdl1_1.pdb",
    ] and os.path.isfile(os.path.join(outo, "04_pdl1", ".shard_markers", "generate_shard_0_of_2.done"))
    assert json.load(open(os.path.join(outo, "stub_argv.json")))[-4:] == ["--shard-id", "0", "--num-shards", "2"]
    stack.reset_for_tests()
    t_stub = os.path.getmtime(os.path.join(outo, "stub_argv.json"))
    rc, man = design.run(req, outo, "off", num_shards=2, shard_id=0)
    err = capsys.readouterr().err
    assert (
        rc == 0
        and man["status"] == "skipped"
        and "stock" not in man
        and "incomplete" not in man
        and os.path.getmtime(os.path.join(outo, "stub_argv.json")) == t_stub
    ), man
    assert (
        "[genie3-opt] NOTE Skipping shard 0/2, which is already complete" in err
        and "[genie3-opt] incomplete:" not in err
    ), err[-800:]
    assert (
        design.shard_slice(4, 1, 2) == (2, 4)
        and design.shard_slice(4, 5, 8) == (4, 4)
        and design.shard_slice(5, 1, 3) == (2, 4)
        and design.shard_slice(4, None, None) == (0, 4)
        and design.shard_slice(4, 3, 1) == (0, 4)
    )
    assert stack.driver_command(modes.resolve("exact"), "r.yaml", "/o", shard=(1, 2))[-4:] == [
        "--shard-id",
        "1",
        "--num-shards",
        "2",
    ] and "--shard-id" not in stack.driver_command(modes.resolve("exact"), "r.yaml", "/o", shard=(0, 1))


def test_stock_line_reports_the_proof(tmp_path, monkeypatch, capsys):
    _stubs.box(str(tmp_path), monkeypatch)
    rc, man = design.run(_stubs.request(str(tmp_path), n_sample=1), str(tmp_path / "s"), "off")
    out = capsys.readouterr()
    lines = [ln for ln in (out.out + out.err).splitlines() if " STOCK proof=" in ln]
    assert rc == 0 and len(lines) == 1, (rc, out.out[-800:], out.err[-800:])
    assert re.search(
        r"^\[genie3-opt\] STOCK proof=ok pinned=True files_checked=\d+ git_head=\S+ modified=0 forbidden_env=0 kit_modules=0 kit_dirs=0 autoload=False torch=False genie3=False$",
        lines[0],
    ), lines[0]
    k = [ln for ln in (out.out + out.err).splitlines() if " KERNELS route=stock" in ln]
    assert len(k) == 1 and re.search(
        r"^\[genie3-opt\] KERNELS route=stock tf32_matmul=False cudnn_tf32=default float32_matmul_precision=default torch=\S+ overrides=none source=environment$",
        k[0],
    ), k
    assert man["stock"]["kernels"]["tf32_matmul"] is False and man["stock"]["kernels"]["overrides"] == {}


def test_the_stock_child_never_inherits_a_tf32_override(tmp_path, monkeypatch, capsys):
    """Check that TF32 override variables are removed from the upstream child process."""
    _stubs.box(str(tmp_path), monkeypatch)
    monkeypatch.setenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "1")
    monkeypatch.setenv("NVIDIA_TF32_OVERRIDE", "1")
    env, stripped, absent = design.stock_environment()
    assert (
        "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE" not in env
        and "NVIDIA_TF32_OVERRIDE" not in env
        and {"TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "NVIDIA_TF32_OVERRIDE"} <= set(stripped)
    )
    assert (
        design.kernels_census(env)["tf32_matmul"] is False
        and design.kernels_census({"NVIDIA_TF32_OVERRIDE": "1"})["tf32_matmul"] is True
    )
    assert (
        design.kernels_census({"NVIDIA_TF32_OVERRIDE": "1"})["overrides"] == {"NVIDIA_TF32_OVERRIDE": "1"}
        and design.kernels_census({"NVIDIA_TF32_OVERRIDE": "0"})["tf32_matmul"] is False
    )
    rc, man = design.run(_stubs.request(str(tmp_path)), str(tmp_path / "o"), "off")
    assert (
        rc == 0
        and man["stock"]["kernels"]["tf32_matmul"] is False
        and "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE" in man["stock"]["env_stripped"]
    )
    assert "overrides=none" in capsys.readouterr().err


def test_a_design_count_that_cannot_be_stated_up_front_is_named(tmp_path, monkeypatch, capsys):
    _stubs.box(str(tmp_path), monkeypatch)
    req = _stubs.request(str(tmp_path), selections=None, n_sample=4, extra={"paths.dataset": "data/design/not_there"})
    out = str(tmp_path / "u")
    rc, man = design.run(req, out, "exact")
    err = capsys.readouterr().err
    assert (
        rc == 0
        and man["status"] == "ok"
        and man["request"]["designs_expected"] is None
        and man["request"]["problems"] == []
    ), man
    assert man["designs_expected_unknown"].startswith(
        "the problems in paths.dataset='data/design/not_there' couldn't be listed"
    )
    assert (
        "[genie3-opt] NOTE The expected number of designs is unknown, because the problems in" in err
        and " designs=unknown seed=" in err
        and "[genie3-opt] NOTE Wrote " in err
        and "incomplete" not in man
    ), err[-900:]
    stack.reset_for_tests()
    out7 = str(tmp_path / "u7")
    rc, man = design.run(req, out7, "exact", num_shards=8, shard_id=7)
    err = capsys.readouterr().err
    assert (
        rc == 0
        and man["status"] == "ok"
        and man["request"]["design_indices"] == [4, 4]
        and "driver_pass" not in man
        and man["shard_markers"] == [os.path.join(out7, ".shard_markers", "generate_shard_7_of_8.done")]
    ), man
    assert "[genie3-opt] NOTE Shard 7/8 has no designs to generate" in err and "] RUN mode=" not in err, err[-600:]
