"""Tests for selecting shared or per-machine JIT cache directories."""

import os
import subprocess
import shutil

import pytest

from .. import launch as LA, modes as MD
from ._paths import ROOT, PINS

PREFIXES = PINS["stock_environment"]["must_be_absent_prefixes"]
ROOT_SHARED = "/shared/jit-cache"  # Example shared root that every machine mounts.
SHARED = {
    "TRITON_CACHE_DIR": f"{ROOT_SHARED}/torch2.11.0-cu128-sm90/triton",
    "TORCHINDUCTOR_CACHE_DIR": f"{ROOT_SHARED}/torch2.11.0-cu128-sm90/inductor",
}
WITH_ROOT = dict(SHARED, MODEL_OPT_JIT_ROOT=ROOT_SHARED)


def test_forms_and_dirs(tmp_path):
    assert (
        MD.JIT_CACHE_FORMS == ("shared", "per-box")
        and MD.jit_cache_form(None) == "shared"
        and MD.jit_cache_form(" per-box ") == "per-box"
    )
    for bad in ("local", ""):
        if bad == "":
            assert MD.jit_cache_form(bad) == "shared"
            continue
        with pytest.raises(ValueError, match="must be shared or per-box"):
            MD.jit_cache_form(bad)
    assert (
        MD.jit_cache_dirs("shared", key="torch2.11.0-cu128-sm90", shared_root=ROOT_SHARED)
        == SHARED
        == MD.jit_cache_dirs("shared", key="torch2.11.0-cu128-sm90", shared_root=ROOT_SHARED + "/")
    )
    with pytest.raises(ValueError, match="requires a key"):
        MD.jit_cache_dirs("shared", shared_root=ROOT_SHARED)
    with pytest.raises(ValueError, match=MD.JIT_SHARED_ROOT_VAR + " is not set"):
        MD.jit_cache_dirs("shared", key="torch2.11.0-cu128-sm90")
    d = MD.jit_cache_dirs("per-box", local_root=str(tmp_path))
    assert d == {"TRITON_CACHE_DIR": f"{tmp_path}/triton", "TORCHINDUCTOR_CACHE_DIR": f"{tmp_path}/inductor"}
    fresh = MD.jit_cache_dirs("per-box")
    assert not fresh["TRITON_CACHE_DIR"].startswith(ROOT_SHARED + "/") and os.path.isdir(
        os.path.dirname(fresh["TRITON_CACHE_DIR"])
    )
    shutil.rmtree(os.path.dirname(fresh["TRITON_CACHE_DIR"]))
    assert (
        MD.jit_cache_state(WITH_ROOT)["form"] == "shared"
        and MD.jit_cache_state(WITH_ROOT)["shared_root"] == ROOT_SHARED
    )
    assert MD.jit_cache_state(SHARED)["form"] == "per-box"
    assert (
        MD.jit_cache_state(dict(d, MODEL_OPT_JIT_ROOT=ROOT_SHARED))["form"] == "per-box"
        and MD.jit_cache_state({})["form"] == "unset"
    )


def test_det_arms_get_a_per_box_cache(tmp_path):
    base = dict(WITH_ROOT, HF_HOME="/data/hf", PATH="/usr/bin", EF2INV_JIT_LOCAL_ROOT=str(tmp_path))
    env0 = LA.arm_env(MD.MODES["exact"], PREFIXES, base=base, det=0)
    assert {k: env0[k] for k in SHARED} == SHARED
    env1 = LA.arm_env(MD.MODES["exact"], PREFIXES, base=base, det=1)
    assert (
        env1["TRITON_CACHE_DIR"] == f"{tmp_path}/triton" and env1["TORCHINDUCTOR_CACHE_DIR"] == f"{tmp_path}/inductor"
    )
    assert not [k for k in env1 if k.startswith("EF2INV_")] and not [k for k in env0 if k.startswith("EF2INV_")]
    assert LA.det_cache(base, 1) == {"form": "per-box", "explicit": False} and LA.det_cache(base, 0)["form"] == "shared"
    shared = dict(base, EF2INV_JIT_CACHE="shared")
    assert LA.det_cache(shared, 1) == {"form": "shared", "explicit": True}
    assert {k: LA.arm_env(MD.MODES["exact"], PREFIXES, base=shared, det=1)[k] for k in SHARED} == SHARED
    with pytest.raises(ValueError, match="must be shared or per-box"):
        LA.det_cache(dict(base, EF2INV_JIT_CACHE="local"), 1)


@pytest.mark.skipif(not shutil.which("bash"), reason="bash")
def test_a100_env(tmp_path):
    def source(
        env, echo='"$TRITON_CACHE_DIR|$TORCHINDUCTOR_CACHE_DIR|$EF2INV_GPU|$EF2INV_GPU_MIB|$EF2INV_REQUIRE_FAST_ENV"'
    ):
        r = subprocess.run(
            ["bash", "-c", f'set -a; source configs/a100.env && echo {echo}'],
            cwd=ROOT,
            env=dict(dict(PATH=os.environ["PATH"], HOME=str(tmp_path)), **env),
            capture_output=True,
            text=True,
        )
        return r.returncode, r.stdout.strip(), r.stderr.strip()

    rc, out, err = source({"MODEL_OPT_JIT_ROOT": ROOT_SHARED, "EF2INV_JIT_KEY": "torch2.11.0-cu128-sm80"})
    assert (
        (rc, err) == (0, "")
        and out
        == f"{ROOT_SHARED}/torch2.11.0-cu128-sm80/triton|{ROOT_SHARED}"
        "/torch2.11.0-cu128-sm80/inductor|A100|81920|40960|1"
    )
    rc, out, err = source({})
    assert (rc, err) == (0, "") and out == "||A100|81920|40960|1"
    rc, out, err = source({"MODEL_OPT_TARGET_GPU": "NVIDIA A100 80GB PCIe"})
    assert rc == 0 and out.split("|")[2] == "NVIDIA A100 80GB PCIe"
    rc, out, err = source({"MODEL_OPT_JIT_ROOT": ROOT_SHARED, "PATH": "/usr/bin:/bin"}, echo='"$TRITON_CACHE_DIR"')
    assert (
        rc == 3
        and "configs/a100.env: could not compute the key for the shared compile cache" in err
        and "EF2INV_JIT_KEY=torch2.11.0-cu128-sm80" in err
    )
    rc, out, err = source(
        {
            "MODEL_OPT_JIT_ROOT": ROOT_SHARED,
            "EF2INV_JIT_CACHE": "per-box",
            "EF2INV_JIT_LOCAL_ROOT": str(tmp_path / "jit"),
        },
        echo='"$TRITON_CACHE_DIR"',
    )
    assert rc == 0 and out == f"{tmp_path}/jit/triton"


def test_h100_env_switch(tmp_path):
    def source(extra_env):
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), **extra_env}
        r = subprocess.run(
            ["bash", "-c", 'set -a; source configs/h100.env && echo "$TRITON_CACHE_DIR|$TORCHINDUCTOR_CACHE_DIR"'],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
        )
        return r.returncode, r.stdout.strip(), r.stderr

    assert source({"MODEL_OPT_JIT_ROOT": ROOT_SHARED}) == (0, "|".join(SHARED.values()), "")
    assert source({}) == (0, "|", "")
    rc, out, err = source({"EF2INV_JIT_CACHE": "shared"})
    assert rc == 2 and out == "" and "MODEL_OPT_JIT_ROOT is not set" in err and "EF2INV_JIT_CACHE=per-box" in err
    rc, out, _ = source(
        {
            "EF2INV_JIT_CACHE": "per-box",
            "EF2INV_JIT_LOCAL_ROOT": str(tmp_path),
            "TRITON_CACHE_DIR": SHARED["TRITON_CACHE_DIR"],
        }
    )
    assert rc == 0 and out == f"{tmp_path}/triton|{tmp_path}/inductor"
    rc, out, err = source({"EF2INV_JIT_CACHE": "local"})
    assert rc != 0 and "not a known value" in err


def test_per_box_default_root_is_a_private_fresh_directory(tmp_path):
    import stat

    def source(extra_env):
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "TMPDIR": str(tmp_path), **extra_env}
        r = subprocess.run(
            ["bash", "-c", 'set -a; source configs/h100.env && echo "$TRITON_CACHE_DIR|$TORCHINDUCTOR_CACHE_DIR|$$"'],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
        )
        return r.returncode, r.stdout.strip(), r.stderr

    rc, out, err = source({"EF2INV_JIT_CACHE": "per-box"})
    assert rc == 0 and err == "", (rc, out, err)
    triton, inductor, pid = out.split("|")
    root = os.path.dirname(triton)
    assert root == os.path.dirname(inductor) and triton.endswith("/triton") and inductor.endswith("/inductor")
    assert os.path.dirname(root) == str(tmp_path) and os.path.basename(root).startswith("ef2inv-jitcache-"), root
    assert not os.path.basename(root).endswith("-" + pid), root
    assert os.path.isdir(root) and stat.S_IMODE(os.stat(root).st_mode) == 0o700, oct(os.stat(root).st_mode)
    assert os.path.dirname(source({"EF2INV_JIT_CACHE": "per-box"})[1].split("|")[0]) != root
    rc, out, _ = source({"EF2INV_JIT_CACHE": "per-box", "EF2INV_JIT_LOCAL_ROOT": str(tmp_path / "named")})
    assert (
        rc == 0
        and out.split("|")[:2] == [f"{tmp_path}/named/triton", f"{tmp_path}/named/inductor"]
        and os.path.isdir(tmp_path / "named")
    )
    text = open(os.path.join(ROOT, "configs", "h100.env")).read()
    assert "ef2inv-jitcache-$$" not in text and 'mktemp -d "${TMPDIR:-/tmp}/ef2inv-jitcache-XXXXXXXX"' in text


def test_check_report_forms():
    from .. import cli

    key = "torch2.11.0-cu128-sm90"
    pb = []
    rep = cli.jit_cache_report(dict(WITH_ROOT), key, pb)
    assert rep["form"] == "shared" and rep["shared_root"] == ROOT_SHARED and pb == []
    pb = []
    rep = cli.jit_cache_report(
        {"MODEL_OPT_JIT_ROOT": ROOT_SHARED, "TRITON_CACHE_DIR": f"{ROOT_SHARED}/torch2.13.0-cu130-sm90/triton"}, key, pb
    )
    assert pb == [] and len(rep["notes"]) == 1 and "does not contain this environment's cache key" in rep["notes"][0]
    pb = []
    rep = cli.jit_cache_report(
        {
            "EF2INV_JIT_CACHE": "per-box",
            "TRITON_CACHE_DIR": "/tmp/ef2inv-jitcache-858/triton",
            "TORCHINDUCTOR_CACHE_DIR": "/tmp/ef2inv-jitcache-858/inductor",
        },
        key,
        pb,
    )
    assert rep["form"] == "per-box" and pb == []
    pb = []
    rep = cli.jit_cache_report(dict(WITH_ROOT, EF2INV_JIT_CACHE="per-box"), key, pb)
    assert pb == [] and len(rep["notes"]) == 1 and "directories are shared" in rep["notes"][0]
    pb = []
    rep = cli.jit_cache_report(dict(SHARED, EF2INV_JIT_CACHE="shared"), key, pb)
    assert pb == [] and len(rep["notes"]) == 1 and "directories are per-box" in rep["notes"][0]
    pb = []
    cli.jit_cache_report(dict(WITH_ROOT, EF2INV_JIT_CACHE="local"), key, pb)
    assert len(pb) == 1 and "must be shared or per-box" in pb[0]
    pb = []
    assert cli.jit_cache_report({}, None, pb)["form"] == "unset" and pb == []


KEY = "torch2.11.0-cu128-sm90"


def test_launch_base_completes_the_jit_pair_by_the_shared_root_rule():
    T, I = SHARED["TRITON_CACHE_DIR"], SHARED["TORCHINDUCTOR_CACHE_DIR"]
    base, notes = LA.launch_base({"TRITON_CACHE_DIR": T, "MODEL_OPT_JIT_ROOT": ROOT_SHARED, "HOME": "/root"})
    assert base["TORCHINDUCTOR_CACHE_DIR"] == I and base["TRITON_CACHE_DIR"] == T and base["HOME"] == "/root"
    assert len(notes) == 1 and notes[0][0] == "TORCHINDUCTOR_CACHE_DIR unset" and I in notes[0][1]
    base, notes = LA.launch_base(
        {
            "TRITON_CACHE_DIR": T,
            "MODEL_OPT_JIT_ROOT": ROOT_SHARED + "/",
            "TORCHINDUCTOR_CACHE_DIR": "/tmp/torchinductor_root",
        }
    )
    assert base["TORCHINDUCTOR_CACHE_DIR"] == I and "torch's default" in notes[0][0]
    base, notes = LA.launch_base({"TORCHINDUCTOR_CACHE_DIR": I, "MODEL_OPT_JIT_ROOT": ROOT_SHARED})
    assert base["TRITON_CACHE_DIR"] == T and notes[0][0] == "TRITON_CACHE_DIR unset"
    for untouched in (
        dict(WITH_ROOT),
        {},
        {"TRITON_CACHE_DIR": T},
        {"MODEL_OPT_JIT_ROOT": ROOT_SHARED},
        {"TRITON_CACHE_DIR": "/tmp/ef2inv-jitcache-1/triton", "MODEL_OPT_JIT_ROOT": ROOT_SHARED},
        {"TRITON_CACHE_DIR": ROOT_SHARED, "MODEL_OPT_JIT_ROOT": ROOT_SHARED},
        {"TRITON_CACHE_DIR": T, "TORCHINDUCTOR_CACHE_DIR": "/elsewhere/inductor", "MODEL_OPT_JIT_ROOT": ROOT_SHARED},
    ):
        base, notes = LA.launch_base(dict(untouched))
        assert base == untouched and notes == [], untouched
    assert (
        LA.TORCH_DEFAULT_INDUCTOR_RE.match("/tmp/torchinductor_root")
        and not LA.TORCH_DEFAULT_INDUCTOR_RE.match("/tmp/torchinductor_root/x")
        and not LA.TORCH_DEFAULT_INDUCTOR_RE.match(I)
    )


def test_the_arms_jit_dirs_are_judged_not_the_launching_process():
    from .. import cli

    T, I = SHARED["TRITON_CACHE_DIR"], SHARED["TORCHINDUCTOR_CACHE_DIR"]
    problems = []
    rep = cli.jit_cache_report(
        {
            "TRITON_CACHE_DIR": T,
            "TORCHINDUCTOR_CACHE_DIR": "/tmp/torchinductor_root",
            "MODEL_OPT_JIT_ROOT": ROOT_SHARED,
        },
        KEY,
        problems,
    )
    assert problems == [] and rep["notes"] == [
        f"TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor_root does not contain this environment's cache key ({KEY})"
    ]
    mode = MD.MODES["off"]
    base, _ = LA.launch_base({"TRITON_CACHE_DIR": T, "MODEL_OPT_JIT_ROOT": ROOT_SHARED})
    for det, want_form in ((1, "per-box"), (0, "shared")):
        env = LA.arm_env(mode, PREFIXES, base=base, det=det)
        view = LA.arm_jit_view(base, env)
        problems = []
        rep = cli.jit_cache_report(view, KEY, problems)
        assert problems == [] and rep["notes"] == [] and rep["form"] == want_form, (det, rep, problems)
        if det == 0:
            assert env["TRITON_CACHE_DIR"] == T and env["TORCHINDUCTOR_CACHE_DIR"] == I
        else:
            assert not env["TRITON_CACHE_DIR"].startswith(ROOT_SHARED) and os.path.dirname(
                env["TRITON_CACHE_DIR"]
            ) == os.path.dirname(env["TORCHINDUCTOR_CACHE_DIR"])
    b2 = dict(base, EF2INV_JIT_CACHE="shared")
    env = LA.arm_env(mode, PREFIXES, base=b2, det=1)
    problems = []
    assert (
        cli.jit_cache_report(LA.arm_jit_view(b2, env), KEY, problems)["form"] == "shared"
        and problems == []
        and env["TORCHINDUCTOR_CACHE_DIR"] == I
    )
    b3 = dict(base, EF2INV_JIT_CACHE="per-box")
    env = LA.arm_env(mode, PREFIXES, base=b3, det=0)
    problems = []
    rep = cli.jit_cache_report(LA.arm_jit_view(b3, env), KEY, problems)
    assert problems == [] and rep["notes"] and "directories are shared" in rep["notes"][0]


def test_design_resolves_the_jit_pair_through_launch_context(monkeypatch, tmp_path, capsys):
    from .. import cli
    from .test_model_switches import _design_rig

    ns, card, runs, writes = _design_rig(monkeypatch, tmp_path)
    card("NVIDIA H100 80GB HBM3", 81559)
    monkeypatch.setenv("TRITON_CACHE_DIR", SHARED["TRITON_CACHE_DIR"])
    monkeypatch.setenv("MODEL_OPT_JIT_ROOT", ROOT_SHARED)
    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)
    monkeypatch.delenv("EF2INV_JIT_CACHE", raising=False)
    monkeypatch.delenv("EF2INV_JIT_LOCAL_ROOT", raising=False)
    for det in (1, 0):
        assert cli.cmd_design(ns(det=det)) == 0
        argv, env = runs[-1]
        assert argv[argv.index("--det") + 1] == str(det)
        if det >= 1:
            assert (
                not env["TRITON_CACHE_DIR"].startswith(ROOT_SHARED)
                and env["TORCHINDUCTOR_CACHE_DIR"]
                and os.path.dirname(env["TRITON_CACHE_DIR"]) == os.path.dirname(env["TORCHINDUCTOR_CACHE_DIR"])
            )
        else:
            assert {v: env[v] for v in MD.JIT_DIR_VARS} == SHARED
        err = capsys.readouterr().err
        assert (
            err.count("NOTE TORCHINDUCTOR_CACHE_DIR unset") == 1
            and f"JIT det={det} cache={'per-box' if det else 'shared'} judged=arm "
            f"form={'per-box' if det else 'shared'} key={KEY}"
            in err
        ), err
    src = open(cli.__file__, encoding="utf-8").read()
    body = src[src.index("def cmd_design(") :]
    body = body[: body.index("\ndef ", 10)]
    assert "launch_context(a, a.det)" in body and "L.arm_env(" not in body and "det_cache(" not in body
