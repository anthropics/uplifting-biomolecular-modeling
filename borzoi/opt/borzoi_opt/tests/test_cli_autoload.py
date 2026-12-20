"""Tests for the CLI, mode selection and the BORZOI_OPT autoload hook."""

import json
import os
import subprocess
import sys

import pytest

from .. import _autoload, cli, kit, modes, stock_sad
from ._fixtures import TREE_OPT, clean_env, installed_here, make_root, write_pinned_functions

DOCUMENTED_COMMAND = [
    "-f", "hg38.ml.fa", "-o", "out", "--rc", "--stats", "SAD,logSAD,D2,logD2", "-t", "targets.txt", "-u", "params.json",
    "model0_best.h5", "variants.vcf",
]


def test_stock_arguments_pass_through_unread():
    own, rest = cli.split_own(["--mode", "exact"] + DOCUMENTED_COMMAND, ("--mode", "--det"), ("--allow-partial",))
    assert own == {"mode": "exact"} and rest == DOCUMENTED_COMMAND
    worker_form = ["opts.pkl", "params.json", "model0_best.h5", "variants.vcf", "3"]
    own, rest = cli.split_own(
        ["--det", "1", "--allow-partial"] + worker_form, ("--mode", "--det"), ("--allow-partial",)
    )
    assert own == {"det": "1", "allow_partial": True} and rest == worker_form
    assert cli.det_from({}) is False and cli.det_from({"det": "1"}) is True and cli.det_from({"det": "0"}) is False
    with pytest.raises(cli.CliError):
        cli.det_from({"det": "yes"})


def test_own_options_and_mode_selection(monkeypatch):
    own, rest = cli.split_own(["--mode", "exact", "--det", "1", "-o", "x", "a", "b", "c"], ("--mode", "--det"), ())
    assert own == {"mode": "exact", "det": "1"} and rest == ["-o", "x", "a", "b", "c"]
    own, rest = cli.split_own(["--det=0", "--mode", "off", "a"], ("--mode", "--det"), ())
    assert own == {"det": "0", "mode": "off"} and rest == ["a"]
    own, rest = cli.split_own(["--mode=off", "--", "--mode", "x"], ("--mode",), ())
    assert own == {"mode": "off"} and rest == ["--mode", "x"]
    monkeypatch.delenv("BORZOI_OPT", raising=False)
    assert cli.resolve_mode(None) == "exact" and cli.resolve_mode("off") == "off"
    with pytest.raises(modes.ActivationError):
        cli.resolve_mode("fast")  # Borzoi has no `fast` mode.
    monkeypatch.setenv("BORZOI_OPT", "off")
    assert cli.resolve_mode(None) == "off" and cli.resolve_mode("off") == "off"
    with pytest.raises(cli.CliError):
        cli.resolve_mode("exact")


def test_check_exit_codes(tmp_path, monkeypatch, capsys):
    r = make_root(tmp_path)
    clean_env(monkeypatch, r["env"])
    assert cli.main(["check", "--mode", "exact"]) == 0
    assert cli.main(["check", "--mode", "off", "--json"]) == 0
    assert (
        cli.main(["check", "--mode", "exact", "--det", "1"]) == 0
        and cli.main(["check", "--det", "2"]) == cli.EXIT_USAGE
    )
    assert cli.main(["check", "--mode", "nope"]) == cli.EXIT_NOT_ACTIVE
    assert cli.main(["nonsense"]) == cli.EXIT_USAGE
    assert cli.main([]) == cli.EXIT_USAGE and cli.main(["--help"]) == 0
    assert cli.main(["check", "--mode", "fast"]) == cli.EXIT_NOT_ACTIVE
    monkeypatch.setenv("KIT_FWD", "0")
    assert cli.main(["check", "--mode", "exact"]) == cli.EXIT_NOT_ACTIVE
    err = capsys.readouterr().err
    assert "[borzoi-opt] NOT ACTIVE:" in err and "KIT_FWD" in err


def test_sad_off_runs_the_stock_in_a_proven_clean_subprocess(tmp_path, monkeypatch, capsys):
    r = make_root(tmp_path)
    clean_env(
        monkeypatch,
        {
            **r["env"],
            "KIT_OTHER": "1",
            "KIT_FWD": "1",
            "BORZOI_OPT": "off",
            "PYTHONPATH": r["kit_dir"] + os.pathsep + os.path.join(r["kit_dir"], "optimized_scripts") + os.pathsep + TREE_OPT,
        },
    )
    out = os.path.join(str(tmp_path), "out_off")
    args = [
        "sad", "--mode", "off", "-f", "g.fa", "-o", out, "--rc", "--stats", "SAD,D2", "-t", "t.txt",
        "-u", "p.json", "m.h5", "v.vcf",
    ]
    rc = cli.main(args)
    err = capsys.readouterr().err
    assert rc == 0, err
    assert (
        "[borzoi-opt] OFF route=cli entry=" + r["stock_sad"] in err
        and "pinned=true" in err
        and "ignored_env=BORZOI_OPT,KIT_FWD,KIT_OTHER" in err
    )
    assert "[borzoi-opt] EXIT mode=off rc=0 stock_proof=ok kit_modules_after=none" in err
    rec = json.load(open(os.path.join(out, "fake_stock.json")))
    assert (
        rec["args"] == ["p.json", "m.h5", "v.vcf"]
        and rec["env_KIT"] == []
        and rec["env_BORZOI_OPT"] is None
        and rec["modules_kitlib"] == []
    )
    assert os.listdir(out) == ["fake_stock.json"]


STAMP_ALL_APPLIED = {
    "kit": "pipeline_tf.optimized_scripts",
    "onehot": {"kit_onehot": "LUT", "replaced": "baskerville.dna.dna_1hot"},
    "forward": {
        "kit_fwd": "graph_copy_free",
        "enabled": True,
        "graph": "tf.function(jit_compile=False) from call 2; call 1 eager",
        "n_calls": 5,
        "n_eager_calls": 1,
        "n_graph_calls": 4,
        "n_traces": 1,
        "n_copy_free": 5,
        "n_stock_calls": 0,
    },
    "post_applies": True,
    "pool": {"threads": 4},
    "post": {
        "kit_post": "column_chunked_threaded_pipelined",
        "writer": {"writer": "exact"},
        "n_variants": 5,
        "n_fallback_stock_path": 0,
    },
}


def _fake_job(stamp, rc=0):
    """Return a stub job runner that writes `stamp` into KIT_STAMP_DIR and returns `rc`."""

    def call(cmd, env=None, **kw):
        if stamp is not None:
            json.dump(stamp, open(os.path.join(env["KIT_STAMP_DIR"], "kit_stamp.json"), "w"))
        return rc

    return call


def test_sad_exact_exit_rule_from_the_kit_stamp(tmp_path, monkeypatch, capsys):
    import copy

    r = make_root(tmp_path)
    clean_env(monkeypatch, r["env"])
    n = [0]

    def run(stamp, extra=(), rc=0, env=None):
        n[0] += 1
        out = os.path.join(str(tmp_path), f"out_{n[0]}")
        for k, v in (env or {}).items():
            monkeypatch.setenv(k, v)
        monkeypatch.setattr(cli, "run_job", _fake_job(stamp, rc))
        code = cli.main(["sad", "--mode", "exact", *extra, "-o", out, "-t", "t.txt", "p.json", "m.h5", "v.vcf"])
        for k in env or {}:
            monkeypatch.delenv(k)
        assert not os.path.exists(out)
        return code, capsys.readouterr().err

    def judged(stamp):
        return modes.applied(modes.resolve("exact", read_gpu=False), stamp)

    code, err = run(STAMP_ALL_APPLIED)
    assert code == 0, err
    j = judged(STAMP_ALL_APPLIED)
    assert (
        j["partial"] == []
        and j["gated"] == []
        and j["routed"] == []
        and sorted(j["levers_applied"]) == sorted(modes.resolve("exact", read_gpu=False)["levers"])
    )
    assert (
        "WARNING" not in err
        and "ROUTED" not in err
        and "[borzoi-opt] EXIT mode=exact rc=0 kit=pipeline_tf.optimized_scripts post_applies=true writer=exact pool=4 "
        "partial=none allow_partial=off gated=0 routed=0"
        in err
    )
    st = copy.deepcopy(STAMP_ALL_APPLIED)
    st["post"]["n_fallback_stock_path"] = 2
    code, err = run(st)
    assert code == 0, err
    assert (
        (
            "[borzoi-opt] ROUTED post=original:shape — pipelined_chunked_post: 2/7 variants used the original "
            "post-processing, because their predictions have an unsupported shape (not an error)"
        )
        in err
        and "NOT ACTIVE" not in err
        and "WARNING" not in err
        and "GATED" not in err
    )
    j = judged(st)
    assert (
        j["partial"] == []
        and j["routed_levers"] == []
        and "pipelined_chunked_post" in j["levers_applied"]
        and len(j["routed"]) == 1
    )
    assert "partial=none allow_partial=off gated=0 routed=1" in err
    code, err = run(st, extra=("--allow-partial",))
    assert code == 0 and "allow_partial=on" in err and "NOT ACTIVE" not in err and "routed=1" in err
    st = copy.deepcopy(STAMP_ALL_APPLIED)
    st["forward"].update(n_graph_calls=2, n_eager_calls=3)
    code, err = run(st)
    assert (
        code == 0
        and "WARNING" in err
        and judged(st)["partial"] == ["graph_forward"]
        and "2 of 4 calls after the first ran the traced graph" in err
    )
    st = copy.deepcopy(STAMP_ALL_APPLIED)
    st["forward"].update(n_traces=2)
    assert judged(st)["partial"] == []  # An extra trace is expected for sites with more than two alleles.
    st = copy.deepcopy(STAMP_ALL_APPLIED)
    st["forward"].update(n_calls=1, n_copy_free=1, n_graph_calls=0, n_traces=0)
    st["post"].update(n_variants=1)
    assert judged(st)["partial"] == [] and "graph_forward" in judged(st)["levers_applied"]
    st = copy.deepcopy(STAMP_ALL_APPLIED)
    st["forward"].update(n_stock_calls=1)
    st["post"]["writer"]["writer"] = "other"
    code, err = run(st)
    j = judged(st)
    assert (
        code == 0
        and "WARNING" in err
        and j["partial"] == ["copy_free_forward", "post_writer"]
    )
    assert (
        "1 of 6 model calls used the original code" in err
        and "the job reported statistics writer 'other'" in err
        and "partial=copy_free_forward,post_writer allow_partial=off" in err
    )
    code, err = run(st, extra=("--allow-partial",))
    assert code == 0 and "[borzoi-opt] WARNING:" in err and "allow_partial=on" in err
    code, err = run(st, env={"BORZOI_OPT_ALLOW_PARTIAL": "1"})
    assert code == 0 and "allow_partial=on" in err
    st = {k: v for k, v in STAMP_ALL_APPLIED.items() if k not in ("post", "pool")}
    st["post_applies"] = False
    code, err = run(st)
    assert code == 0, err
    j = judged(st)
    assert (
        j["partial"] == []
        and j["gated"] == []
        and j["gated_levers"] == []
        and len(j["routed"]) == 1
        and j["routed"][0].startswith(
            "post=original:options — pipelined_chunked_post, post_writer: using the "
            "original post-processing"
        )
    )
    assert j["routed_levers"] == ["pipelined_chunked_post", "post_writer"] and sorted(
        j["levers_applied"]
    ) == ["copy_free_forward", "graph_forward", "kit_stamp", "onehot_lut"]
    assert (
        "[borzoi-opt] ROUTED post=original:options — " in err
        and "post_applies=false writer=none pool=none partial=none allow_partial=off gated=0 routed=1" in err
        and "GATED" not in err
        and "NOT ACTIVE" not in err
    )
    code, err = run(st, extra=("--allow-partial",))
    assert code == 0 and "WARNING" not in err and "routed=1" in err
    code, err = run(None)
    j = judged(None)
    assert (
        code == cli.EXIT_NOT_ACTIVE
        and sorted(j["partial"]) == sorted(modes.resolve("exact", read_gpu=False)["levers"])
        and "did not write its run record" in err
    )
    st = copy.deepcopy(STAMP_ALL_APPLIED)
    st["post"]["n_fallback_stock_path"] = 1
    st["forward"].update(n_stock_calls=1)
    code, err = run(st, rc=1)
    assert (
        code == 1
        and "NOT ACTIVE" not in err
        and "rc=1" in err
        and "partial=copy_free_forward" in err
        and "ROUTED post=original:shape" in err
    )


def test_default_output_is_the_mode_line_and_any_problems(tmp_path, monkeypatch, capfd):
    clean_env(monkeypatch, make_root(tmp_path)["env"])
    monkeypatch.delenv("MODEL_OPT_VERBOSE")
    args = ["-o", str(tmp_path / "out"), "p.json", "m.h5", "v.vcf"]
    assert cli.main(["sad", "--mode", "off", *args]) == 0
    err = capfd.readouterr().err
    assert "[borzoi-opt] OFF route=cli gpu=" in err and err.count("[borzoi-opt") == 1
    monkeypatch.setattr(cli, "run_job", _fake_job(STAMP_ALL_APPLIED))
    assert cli.main(["sad", *args]) == 0
    err = capfd.readouterr().err
    assert "[borzoi-opt] ACTIVE mode=exact route=cli gpu=" in err and err.count("[borzoi-opt") == 1
    monkeypatch.setattr(cli, "run_job", _fake_job({**STAMP_ALL_APPLIED, "post_applies": False}, rc=137))
    assert cli.main(["sad", *args]) == 137
    err = capfd.readouterr().err
    assert "using the original post-processing" in err and "failed with exit code 137" in err


def test_sad_refuses_an_unpinned_stock(tmp_path, monkeypatch, capsys):
    r = make_root(tmp_path)
    clean_env(monkeypatch, r["env"])
    open(r["stock_sad"], "a").write("\n# tampered\n")
    assert (
        cli.main(["sad", "--mode", "off", "-o", str(tmp_path / "o"), "p.json", "m.h5", "v.vcf"]) == cli.EXIT_NOT_ACTIVE
    )
    assert "differs from the pinned version" in capsys.readouterr().err


def test_kit_command_env(tmp_path, monkeypatch):
    r = make_root(tmp_path)
    clean_env(monkeypatch, {**r["env"], "BORZOI_OPT": "exact", "KIT_FWD": "0"})
    assert modes.resolve("exact", read_gpu=False)["ok"] is False
    monkeypatch.delenv("KIT_FWD")
    rep = modes.resolve("exact", read_gpu=False)
    cmd, env = cli.kit_command(rep, ["-o", "x", "a", "b", "c"], "/tmp/stampdir")
    assert cmd == [sys.executable, rep["entry"], "-o", "x", "a", "b", "c"]
    assert "BORZOI_OPT" not in env and env["KIT_FWD"] == "1" and env["KIT_STAMP_DIR"] == "/tmp/stampdir"
    assert "NPY_DISABLE_CPU_FEATURES" not in env  # Without `--det`, NumPy keeps its default CPU features.
    rep = modes.resolve("exact", read_gpu=False, det=True)
    cmd, env = cli.kit_command(rep, [], "/tmp/s")
    assert env["KIT_FWD"] == "1" and all(env[k] == v for k, v in modes.DET_RECIPE.items())
    off = modes.resolve("off", read_gpu=False, det=True)
    cmd, env = cli.stock_command(off, [], str(tmp_path / "o"))
    assert all(env[k] == v for k, v in modes.DET_RECIPE.items()) and not any(k.startswith("KIT_") for k in env)


def test_stock_env_proof(tmp_path, monkeypatch):
    r = make_root(tmp_path)
    clean_env(monkeypatch, r["env"])
    pin = kit.stock_script_pin(kit.ENTRY)["sha256"]
    ok = stock_sad.env_proof(
        [r["kit_dir"]], r["stock_sad"], pin, environ={}, modules={"os": os}, path=["/usr/lib"], meta_path=[]
    )
    assert ok["ok"] and ok["stock_entry_pinned"]
    bad = stock_sad.env_proof(
        [r["kit_dir"]],
        r["stock_sad"],
        pin,
        environ={"KIT_FWD": "1"},
        modules={"os": os},
        path=["/usr/lib"],
        meta_path=[],
    )
    assert not bad["ok"] and bad["forbidden_present"] == ["KIT_FWD"]
    bad2 = stock_sad.env_proof(
        [r["kit_dir"]],
        r["stock_sad"],
        pin,
        environ={},
        modules={"os": os},
        path=[os.path.join(r["kit_dir"], "optimized_scripts")],
        meta_path=[],
    )
    assert not bad2["ok"] and bad2["kit_dirs_on_path"]
    bad3 = stock_sad.env_proof(
        [r["kit_dir"]], r["stock_sad"], "f" * 64, environ={}, modules={"os": os}, path=[], meta_path=[]
    )
    assert not bad3["ok"] and not bad3["stock_entry_pinned"]
    bad4 = stock_sad.env_proof(
        [r["kit_dir"]], r["stock_sad"], pin, environ={}, modules={"os": os, "tensorflow": os}, path=[], meta_path=[]
    )
    assert not bad4["ok"] and bad4["tensorflow_loaded_before_proof"]


def test_autoload_decisions(tmp_path, monkeypatch):
    r = make_root(tmp_path)
    clean_env(monkeypatch, r["env"])
    assert _autoload.decide(environ={}, argv=[r["stock_sad"]])["action"] == "none"
    assert _autoload.decide(environ={"BORZOI_OPT": "off"}, argv=[r["stock_sad"]])["action"] == "none"
    assert _autoload.decide(environ={"BORZOI_OPT": "turbo"}, argv=[r["stock_sad"]])["action"] == "refuse"
    env = {
        "BORZOI_OPT": "exact",
        "MODEL_OPT": r["root"],
        "BORZOI_DIR": r["env"]["BORZOI_DIR"],
        "PATH": os.environ.get("PATH", ""),
    }
    d = _autoload.decide(environ=env, argv=[r["stock_sad"], "-o", "x", "a", "b", "c"])
    assert d["action"] == "swap" and d["kit_entry"] == os.path.join(r["kit_dir"], "optimized_scripts", "borzoi_sad.py")
    d2 = _autoload.decide(environ=env, argv=[os.path.join(r["kit_dir"], "optimized_scripts", "borzoi_sad.py")])
    assert d2["action"] == "active" and d2["report"]["writer"] == "exact" and d2["report"]["env"] == {"KIT_FWD": "1"}
    env_active = dict(env)
    d3 = _autoload.install(environ=env_active, argv=[os.path.join(r["kit_dir"], "optimized_scripts", "borzoi_sad.py")], do_exec=False)
    assert d3["action"] == "active" and env_active["KIT_FWD"] == "1" and d3["env"] == {"KIT_FWD": "1"}
    env_bad = {**env, "KIT_FWD": "0"}
    d4 = _autoload.install(environ=env_bad, argv=[os.path.join(r["kit_dir"], "optimized_scripts", "borzoi_sad.py")], do_exec=False)
    assert d4["action"] == "active" and not d4["report"]["ok"] and env_bad["KIT_FWD"] == "0"
    assert _autoload.decide(environ={**env, "BORZOI_OPT": "turbo"}, argv=[r["stock_sad"]])["action"] == "refuse"
    assert (
        _autoload.decide(environ={**env, "BORZOI_OPT": "fast"}, argv=[r["stock_sad"], "-o", "x", "a", "b", "c"])[
            "action"
        ]
        == "refuse"
    )
    assert _autoload.decide(environ=env, argv=[r["stock_sed"]])["action"] == "engage"
    assert _autoload.decide(environ=env, argv=["-m"])["action"] == "engage"
    other = str(tmp_path / "other.py")
    open(other, "w").write("print(1)\n")
    assert _autoload.decide(environ=env, argv=[other])["action"] == "engage"
    tampered = str(tmp_path / "borzoi_sad.py")
    open(tampered, "w").write("print('not stock')\n")
    dd = _autoload.decide(environ=env, argv=[tampered])
    assert dd["action"] == "engage" and "differs from the pinned version" in dd["reason"]
    cmd = _autoload._exec_argv(
        "/kit/borzoi_sad.py",
        argv=["/stock/borzoi_sad.py", "-o", "x"],
        orig=["python", "-u", "/stock/borzoi_sad.py", "-o", "x"],
    )
    assert cmd == [sys.executable, "-u", "/kit/borzoi_sad.py", "-o", "x"]
    assert _autoload._exec_argv("/kit/borzoi_sad.py", argv=["/stock/borzoi_sad.py", "-o", "x"], orig=None) == [
        sys.executable,
        "/kit/borzoi_sad.py",
        "-o",
        "x",
    ]


def test_the_shipped_pth_is_the_generated_guard():
    import glob, importlib.util

    opt = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    spec = importlib.util.spec_from_file_location("_borzoi_build_backend", os.path.join(opt, "_build_backend.py"))
    backend = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(backend)
    text = open(os.path.join(opt, "borzoi_opt_autoload.pth"), encoding="utf-8").read()
    assert text == backend.pth_text("borzoi_opt", "BORZOI_OPT", "borzoi-opt", 3)
    assert (
        backend.pth_fields(text) == ("borzoi_opt", "BORZOI_OPT", "borzoi-opt", 3)
        and "import borzoi_opt._autoload" in text
    )
    assert len(glob.glob(os.path.join(opt, "*_autoload.pth"))) == 1
    assert isinstance(_autoload.STARTUP, dict) and _autoload.STARTUP["action"] in ("none", "engage")


def test_autoload_hook_end_to_end_swaps_the_stock_for_the_kit_entry(tmp_path, monkeypatch):
    r = make_root(tmp_path)
    clean_env(monkeypatch, r["env"])
    env = {
        **os.environ,
        "BORZOI_OPT": "exact",
        "MODEL_OPT": r["root"],
        "BORZOI_DIR": r["env"]["BORZOI_DIR"],
        "PYTHONPATH": TREE_OPT,
    }
    code = "d = A.install(do_exec=False); print('ACTION', d['action'], d.get('kit_entry'), d.get('env'), d.get('exec'))"
    # Import the hook first, as the .pth does at startup, then set argv[0].
    pre = "import os, sys, borzoi_opt._autoload as A; "
    p = subprocess.run(
        [sys.executable, "-c", pre + "sys.argv = [%r, '-o', 'x', 'a', 'b', 'c']; %s" % (r["stock_sad"], code)],
        env=env,
        capture_output=True,
        text=True,
    )
    assert p.returncode == 0, p.stderr
    assert "ACTION swap" in p.stdout and "optimized_scripts/borzoi_sad.py" in p.stdout and "'KIT_FWD': '1'" in p.stdout
    assert (
        "[borzoi-opt] SWAP mode=exact original=" + r["stock_sad"] in p.stderr
        and p.stderr.count("[borzoi-opt] ACTIVE mode=exact route=env") == 1
    )
    assert "kit_env=KIT_FWD=1 det=off" in p.stderr
    p2 = subprocess.run(
        [sys.executable, "-c", pre + "sys.argv = [%r]; %s" % (r["stock_sed"], code)],
        env=env,
        capture_output=True,
        text=True,
    )
    assert p2.returncode == 0 and "ACTION engage" in p2.stdout and "NOT ACTIVE" not in p2.stderr, p2.stderr


INSTALLED_HERE = installed_here()


@pytest.mark.skipif(INSTALLED_HERE is None, reason="needs this copy of borzoi_opt to be installed (run.sh install)")
def test_installed_pth_hook_swaps_or_refuses_at_interpreter_start(tmp_path, monkeypatch):
    r = make_root(tmp_path)
    clean_env(monkeypatch, r["env"])
    env = {**os.environ, "BORZOI_OPT": "exact", "MODEL_OPT": r["root"], "BORZOI_DIR": r["env"]["BORZOI_DIR"]}
    # The kit entry imports TensorFlow and may fail, so the return code is not checked.
    p3 = subprocess.run(
        [sys.executable, r["stock_sad"], "-o", str(tmp_path / "o3"), "a", "b", "c"],
        env={**env, "BORZOI_OPT": "exact"},
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert "[borzoi-opt] SWAP mode=exact original=" + r["stock_sad"] in p3.stderr, p3.stderr[-2000:]
    assert "fake stock ran" not in p3.stdout
    fake_lib = tmp_path / "baskerville"
    fake_lib.mkdir()
    (fake_lib / "__init__.py").write_text("")
    write_pinned_functions(fake_lib)
    other = tmp_path / "other.py"
    other.write_text(
        "from baskerville import dna, seqnn\n"
        "import os, sys\n"
        "print([name for name in os.environ if name.startswith('KIT_')])\n"
        "print('ran stock lib', dna.dna_1hot.__globals__['__name__'], seqnn.SeqNN.__call__.__module__, sorted(m for "
        "m in sys.modules if m.startswith('kitlib')))\n"
    )
    p4 = subprocess.run(
        [sys.executable, str(other)],
        env={**env, "BORZOI_OPT": "exact", "PYTHONPATH": str(tmp_path)},
        capture_output=True,
        text=True,
    )
    assert p4.returncode == 0, p4.stderr[-2000:]
    assert (
        "ran stock lib kitlib.onehot kitlib.forward ['kitlib', 'kitlib.forward', 'kitlib.onehot', 'kitlib.pinned']"
        in p4.stdout
    ), p4.stdout
    assert (
        "[borzoi-opt] ACTIVE mode=exact route=hook program="
        + str(other)
        + " optimizations=graph_forward,copy_free_forward,onehot_lut kit="
        in p4.stderr
    ), p4.stderr
    assert (
        "[borzoi-opt] EXIT mode=exact route=hook program=" + str(other) + " forward: n_calls=0 " in p4.stderr
        and "onehot=LUT" in p4.stderr
    ), p4.stderr
    assert "KIT_FWD" not in p4.stdout
    p5 = subprocess.run(
        [sys.executable, str(other)],
        env={k: v for k, v in {**env, "PYTHONPATH": str(tmp_path)}.items() if k != "BORZOI_OPT"},
        capture_output=True,
        text=True,
    )
    assert (
        p5.returncode == 0
        and "ran stock lib baskerville.dna baskerville.seqnn []" in p5.stdout
        and "[borzoi-opt]" not in p5.stderr
    )
