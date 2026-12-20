"""End-to-end tests of the `score` command with a stubbed upstream."""

import os

import sys

import pytest

from e1_opt import kit_score, cli, outputs, report, stack
from e1_opt.tests import _stubs

KIT_STUB = '''
import os, subprocess, sys
args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
assert not any(k.startswith(("E1_OPT", "E1_KIT", "MODEL_OPT")) or k == "E1_VARIANT" for k in os.environ), sorted(os.environ)  # No kit variable reaches the child.
print("[e1-opt] KIT vTEST mode=eager size=300m gpu_type=h100 gpu=\\"NVIDIA H100 80GB HBM3\\" num_warps=8 optimizations=2/2", flush=True)
print("[e1-opt] OPTIMIZATION name=rmsnorm_autotune_pin num_warps=8 source=\\"default for this GPU and model size\\" state=on", flush=True)
print("[e1-opt] OPTIMIZATION name=P1_precast state=on", flush=True)
{kernels_print}
rc = subprocess.call([sys.executable, "-m", "E1.tools.score", *args])
sys.exit(rc)
'''.replace("{kernels_print}", _stubs.KERNELS_PRINT)


def _box(monkeypatch, tmp_path, **kw):
    box = _stubs.setup_box(monkeypatch, tmp_path, **kw)
    _stubs.patch_pins_for_stub(monkeypatch, box["pins"], box["variant"], box["caches"])
    return box


def _stub_kit_child(monkeypatch, tmp_path, body=KIT_STUB):
    """Replace the kit's child process with a stub script."""
    stub = tmp_path / "kit_child_stub.py"
    stub.write_text(body)
    monkeypatch.setattr(kit_score, "command", lambda python, tool_args, **kw: [python, str(stub), "--", *tool_args])
    return stub


def _run(capsys, argv):
    rc = cli.main(argv)
    out = capsys.readouterr()
    return rc, out.out.splitlines(), out.err


def _one(items_dir: str, item: str, out: str) -> list:
    """Return upstream's path flags for one item."""
    return [
        "--parent-path",
        os.path.join(items_dir, item, "parent.fasta"),
        "--mutants-path",
        os.path.join(items_dir, item, "mutants.fasta"),
        "--output-path",
        os.path.join(out, item, "scores.csv"),
    ]


def _exit(lines) -> dict:
    m = [report.RE_EXIT.match(s) for s in lines if report.RE_EXIT.match(s)]
    assert len(m) == 1 and report.RE_EXIT.match(lines[-1]), lines
    return m[0].groupdict()


def test_score_off_end_to_end(monkeypatch, tmp_path, capsys):
    box = _box(monkeypatch, tmp_path)
    items = _stubs.write_items(str(tmp_path / "in"), names=("item_a",))
    out = str(tmp_path / "out")
    rc, lines, err = _run(capsys, ["score", "--variant", box["variant"], "--mode", "off", *_one(items, "item_a", out)])
    assert rc == 0, (lines, err)
    assert report.RE_OFF.match(lines[0]) and report.RE_READY.match(lines[1]), lines[:2]
    m = report.RE_STRIPPED.match(lines[2])
    assert m and "MODEL_OPT" in m.group("names").split(","), lines[2]
    kinds = [
        (
            "env"
            if report.RE_ENV_CLEAN.match(s)
            else "score"
            if report.RE_SCORE.match(s)
            else "kernels"
            if report.RE_KERNELS.match(s)
            else "exit"
            if report.RE_EXIT.match(s)
            else "?"
        )
        for s in lines[3:]
    ]
    assert kinds == ["env", "kernels", "score", "exit"], lines
    k = report.RE_KERNELS.match(lines[4])
    assert k.group("runner", "route") == ("off", "stock") and k.group("flash_attn").startswith("engaged:flash_attn@"), (
        lines[4]
    )
    assert [report.RE_SCORE.match(s).group("item") for s in lines if report.RE_SCORE.match(s)] == [
        "scores.csv"
    ] and all(s.startswith("[e1-opt off] Time for") for s in lines if report.RE_SCORE.match(s))
    lst = outputs.listing(outputs.scores_path(out, "item_a"))
    assert lst["present"] and lst["header"] == "id,context_id,score" and lst["n_rows"] == 3 and len(lst["sha256"]) == 64
    x = _exit(lines)
    assert (x["mode"], x["variant"], x["complete"], x["kernels_fallback"], x["rc"]) == (
        "off",
        box["variant"],
        "1",
        "none",
        "0",
    ), lines[-1]
    assert os.listdir(out) == ["item_a"] and os.listdir(os.path.join(out, "item_a")) == ["scores.csv"]


def test_score_exact_relays_the_kits_lines(monkeypatch, tmp_path, capsys):
    box = _box(monkeypatch, tmp_path)
    _stub_kit_child(monkeypatch, tmp_path)
    items = _stubs.write_items(str(tmp_path / "in"), names=("only",))
    out = str(tmp_path / "out")
    rc, lines, err = _run(capsys, ["score", "--variant", box["variant"], *_one(items, "only", out), "--det", "0"])
    assert rc == 0, (lines, err)
    m = report.RE_ACTIVE.match(lines[0])
    assert (
        m
        and m.group("mode") == "exact"
        and m.group("variant") == box["variant"]
        and m.group("kit_mode") == "eager"
        and m.group("gpu") == box["gpu"][0]
    )
    assert lines[0].endswith(" det=0 pins=ok route=score")
    assert report.RE_READY.match(lines[1]) and report.RE_STRIPPED.match(lines[2])
    assert (
        lines[3].startswith("[e1-opt] KIT vTEST mode=eager ")
        and lines[4].startswith("[e1-opt] OPTIMIZATION name=rmsnorm_autotune_pin ")
        and lines[5] == "[e1-opt] OPTIMIZATION name=P1_precast state=on"
    )
    k = report.RE_KERNELS.match(lines[6])
    assert k and k.group("runner", "route", "site") == ("exact", "exact", "kit_attn"), lines[6]
    assert report.RE_SCORE.match(lines[7]) and lines[7].startswith("[e1-opt] Time for scores.csv: ")
    lst = outputs.listing(os.path.join(out, "only", "scores.csv"))
    assert lst["present"] and lst["n_rows"] == 3 and os.listdir(os.path.join(out, "only")) == ["scores.csv"]
    x = _exit(lines)
    assert (x["mode"], x["complete"], x["kernels_fallback"], x["rc"]) == ("exact", "1", "none", "0"), lines[-1]
    # `--model-name` must name a pinned checkpoint.
    stack._reset_for_tests()
    rc, lines, err = _run(
        capsys,
        [
            "score",
            "--model-name",
            f"Profluent-Bio/E1-{box['variant']}",
            *_one(items, "only", str(tmp_path / "out2")),
            "--det",
            "0",
        ],
    )
    assert rc == 0 and report.RE_ACTIVE.match(lines[0]).group("variant") == box["variant"], (lines, err)
    rc, lines, err = _run(
        capsys, ["score", "--model-name", "someone/finetuned-E1", *_one(items, "only", str(tmp_path / "out3"))]
    )
    assert rc == 2 and "--model-name 'someone/finetuned-E1': give one of Profluent-Bio/E1-150m" in err, err
    other = next(v for v in ("150m", "300m", "600m") if v != box["variant"])
    rc, lines, err = _run(
        capsys,
        [
            "score",
            "--model-name",
            f"Profluent-Bio/E1-{other}",
            "--variant",
            box["variant"],
            *_one(items, "only", str(tmp_path / "out4")),
        ],
    )
    assert rc == 2 and lines[0].startswith(
        f"[e1-opt] NOT ACTIVE: --model-name Profluent-Bio/E1-{other} conflicts with --variant {box['variant']}"
    ), (lines, err)


@pytest.mark.parametrize("mode, flash_attn", [("exact", "1"), ("off", "1"), ("off", "0")])
def test_routine_lines_are_hidden_by_default(monkeypatch, tmp_path, capsys, mode, flash_attn):
    box = _box(monkeypatch, tmp_path)
    _stub_kit_child(monkeypatch, tmp_path)
    monkeypatch.delenv("MODEL_OPT_VERBOSE")
    monkeypatch.setenv("USE_FLASH_ATTN", flash_attn)
    items = _stubs.write_items(str(tmp_path / "in"))
    rc, lines, err = _run(
        capsys, ["score", "--variant", box["variant"], "--mode", mode, *_one(items, "item_a", str(tmp_path / "out"))]
    )
    first = report.RE_OFF if mode == "off" else report.RE_ACTIVE
    expected = (
        [first, report.RE_SCORE] if flash_attn == "1" else [first, report.RE_KERNELS, report.RE_SCORE, report.RE_EXIT]
    )
    assert rc == 0 and len(lines) == len(expected), (lines, err)
    assert all(pattern.match(line) for pattern, line in zip(expected, lines)), lines
    assert first.match(lines[0]).group("variant") == box["variant"]


def test_one_assay_in_upstreams_flags_and_everything_else_passes_through(monkeypatch, tmp_path, capsys):
    box = _box(monkeypatch, tmp_path)
    items = _stubs.write_items(str(tmp_path / "in"), names=("only",))
    out = str(tmp_path / "out")
    rc, _, err = _run(
        capsys,
        [
            "score",
            "--variant",
            box["variant"],
            "--parent-path",
            os.path.join(items, "only", "parent.fasta"),
            "--output-path",
            os.path.join(out, "s.csv"),
        ],
    )
    assert rc == 2 and "missing: --mutants-path" in err, err
    for flag in ("--bogus", "--no-such-option"):
        stack._reset_for_tests()
        rc, lines, err = _run(
            capsys,
            [
                "score", "--variant", box["variant"], "--mode", "off",
                *_one(items, "only", str(tmp_path / flag.strip("-"))), flag, "x",
            ],
        )
        assert rc == 1 and _exit(lines)["complete"] == "0" and "unrecognized arguments" in err, (flag, lines, err)
    seen = tmp_path / "seen.txt"
    stub = _stub_kit_child(
        monkeypatch,
        tmp_path,
        KIT_STUB.replace("rc = subprocess.call(", f"open({str(seen)!r}, 'w').write(repr(args)); rc = subprocess.call("),
    )
    stack._reset_for_tests()
    rc, lines, err = _run(
        capsys,
        [
            "score", "--variant", box["variant"], *_one(items, "only", str(tmp_path / "o2")),
            "--context-path", "ctx.fasta", "--scoring-method", "masked_marginal", "--max-batch-tokens", "4096",
            "--context-reduction", "max",
        ],
    )
    args = eval(open(seen).read())
    assert args[0] == "--model-name" and args[2:8:2] == ["--parent-path", "--mutants-path", "--output-path"]
    assert args[8:] == [
        "--context-path", "ctx.fasta", "--scoring-method", "masked_marginal", "--max-batch-tokens", "4096",
        "--context-reduction", "max",
    ]
    assert stub.exists()


def test_the_kit_child_command_is_the_runner_around_upstreams_module():
    cmd = kit_score.command("py", ["--a", "1"], det=1, variant="300m", pins_path="/p.py")
    assert (
        cmd[:3] == ["py", "-m", "e1_opt.kit_score"]
        and cmd[cmd.index("--det") + 1] == "1"
        and cmd[cmd.index("--variant") + 1] == "300m"
        and cmd[-3:] == ["--", "--a", "1"]
    )
    assert "--mode" not in cmd and kit_score.TOOL_MODULE == "E1.tools.score"
    assert (
        kit_score.RE_KIT_LINE.match("[e1-opt] OPTIMIZATION name=P1_precast state=on")
        and kit_score.RE_KIT_LINE.match("[e1-opt] KIT v2.0 mode=eager size=600m")
        and not kit_score.RE_KIT_LINE.match("[e1-opt exact] KERNELS route=exact")
    )


def test_refusals_by_name(monkeypatch, tmp_path, capsys):
    box = _box(monkeypatch, tmp_path)
    items = _stubs.write_items(str(tmp_path / "in"), names=("x",))
    out = str(tmp_path / "out")
    base = ["score", "--variant", box["variant"], *_one(items, "x", out)]
    monkeypatch.setenv("E1_OPT", "off")
    rc, lines, _ = _run(capsys, base + ["--mode", "exact"])
    assert rc == 2 and lines[0].startswith("[e1-opt] NOT ACTIVE: mode exact conflicts with E1_OPT=off")
    monkeypatch.delenv("E1_OPT")
    stack._reset_for_tests()
    monkeypatch.setenv("E1_VARIANT", "600m")
    rc, lines, _ = _run(capsys, base)
    assert (
        rc == 2
        and lines[0].startswith("[e1-opt] NOT ACTIVE: variant ")
        and "conflicts with E1_VARIANT=600m" in lines[0]
    )
    monkeypatch.delenv("E1_VARIANT")
    stack._reset_for_tests()
    rc, lines, _ = _run(capsys, ["score", *_one(items, "x", out)])
    assert (
        rc == 3 and lines[0].startswith("[e1-opt] NOT ACTIVE: no variant given") and report.RE_EXIT.match(lines[1])
    ), lines
    assert _exit(lines)["rc"] == "3" and _exit(lines)["complete"] == "0"
    stack._reset_for_tests()
    rc, lines, err = _run(capsys, base + ["--mode", "quick"])
    assert rc == 2 and "unknown mode" in err
    assert not os.path.isdir(os.path.join(out, "x")) or not os.listdir(os.path.join(out, "x"))


def test_an_untested_card_runs_and_is_named_on_the_line(monkeypatch, tmp_path, capsys):
    name, (cls, mib) = next(iter(stack.CARDS.items()))
    box = _box(monkeypatch, tmp_path, gpu=("NVIDIA H100 NVL", 97871))
    kit_stub = tmp_path / "kit_score_stub.py"
    kit_stub.write_text(KIT_STUB)
    monkeypatch.setattr(kit_score, "command", lambda python, tool_args, **kw: [python, str(kit_stub), "--", *tool_args])
    items = _stubs.write_items(str(tmp_path / "in"), names=("x",))
    out = str(tmp_path / "out")
    rc, lines, err = _run(capsys, ["score", "--variant", box["variant"], *_one(items, "x", out), "--det", "0"])
    assert rc == 0, (lines, err)
    m = report.RE_ACTIVE.match(lines[0])
    assert m and " gpu_type=untested " in lines[0] and " pins=ok " in lines[0], lines[0]
    assert m.group("notes").startswith(
        "GPU 'NVIDIA H100 NVL' (compute capability 9.0, 97871 MiB) is not one of the tested types (a100|h100|h200)"
    ), lines[0]
    assert (
        not any(report.RE_NOT_ACTIVE.match(s) for s in lines)
        and _exit(lines)["rc"] == "0"
        and outputs.listing(outputs.scores_path(out, "x"))["present"]
    )
    stack._reset_for_tests()
    box = _box(monkeypatch, tmp_path / "b", gpu=(name, mib + int(0.03 * mib)))
    rc, lines, _ = _run(
        capsys, ["score", "--variant", box["variant"], "--mode", "off", *_one(items, "x", str(tmp_path / "out2"))]
    )
    off = report.RE_OFF.match(lines[0])
    assert (
        rc == 0
        and off
        and f"reports {mib + int(0.03 * mib)} MiB, but type {cls} normally has {mib} MiB" in off.group("notes")
    ), lines[0]
    stack._reset_for_tests()
    box = _box(monkeypatch, tmp_path / "c")
    monkeypatch.setenv(stack.ENV_TARGET_GPU, "A100")
    rc, lines, _ = _run(
        capsys, ["score", "--variant", box["variant"], "--mode", "off", *_one(items, "x", str(tmp_path / "out3"))]
    )
    assert rc == 0 and "using the config for a100 (MODEL_OPT_TARGET_GPU) on a GPU of type h100" in report.RE_OFF.match(
        lines[0]
    ).group("notes"), lines[0]


def test_another_stock_commit_refuses_and_the_rest_is_named(monkeypatch, tmp_path, capsys):
    """Check that a different installed upstream commit is rejected with exit 3."""
    box = _stubs.setup_box(monkeypatch, tmp_path, commit="0" * 40)
    items = _stubs.write_items(str(tmp_path / "in"), names=("x",))
    out = str(tmp_path / "out")
    rc, lines, err = _run(capsys, ["score", "--variant", box["variant"], "--mode", "off", *_one(items, "x", out)])
    assert rc == 3 and lines[0].startswith(
        "[e1-opt] NOT ACTIVE: the supported version of E1 is required: E1 was installed from commit"
    ), lines[0]
    assert "weights" not in lines[0] and "RMSNorm kernel" not in lines[0]
    rep = stack.status()
    w = rep["pins"]["checks"]["weights"]
    assert (
        w["ok"]
        and w["detail"]["word"] == box["pins"].WEIGHTS_WORDS[1]
        and w["detail"]["sha256"] == box["caches"]["weights_sha256"]
    )
    assert (
        err.splitlines()[0] == f"[e1-opt] {box['pins'].weights_words(w['detail'])}"
        and err.count(box["pins"].WEIGHTS_NOTICE) == 1
    ), err
    assert (
        len(rep["pins"]["refusals"]) == 1
        and any(n.startswith("RMSNorm kernel") for n in rep["pins"]["notes"])
        and rep["pins"]["checks"]["stack"]["ok"]
    )
    assert _exit(lines)["rc"] == "3"
    stack._reset_for_tests()
    box = _stubs.setup_box(monkeypatch, tmp_path / "b")
    rc, lines, err = _run(
        capsys, ["score", "--variant", box["variant"], "--mode", "off", *_one(items, "x", str(tmp_path / "out2"))]
    )
    off = report.RE_OFF.match(lines[0])
    assert (
        rc == 0
        and off
        and off.group("notes").startswith("RMSNorm kernel ")
        and "layer_norm.py has an unexpected checksum" in off.group("notes")
    ), (lines, err)


def test_usage_errors_and_help(monkeypatch, tmp_path, capsys):
    box = _box(monkeypatch, tmp_path)
    items = _stubs.write_items(str(tmp_path / "in"), names=("x",))
    out = str(tmp_path / "out")
    rc, lines, _ = _run(
        capsys,
        [
            "score", "--variant", box["variant"], "--mode", "off", *_one(items, "x", out), "--max-batch-tokens", "4096",
            "--scoring-method", "masked_marginal",
        ],
    )
    assert rc == 0 and _exit(lines)["complete"] == "1"
    rc, lines, _ = _run(
        capsys, ["score", "--variant", box["variant"], "--mode", "big", *_one(items, "x", str(tmp_path / "o2"))]
    )
    assert rc == 3 and lines[0] == "[e1-opt] NOT ACTIVE: mode big is not available for E1 (modes: off|exact)", lines
    rc, lines, _ = _run(capsys, ["check", "--variant", box["variant"], "--mode", "fast"])
    assert rc == 3 and lines[0].startswith("[e1-opt] NOT ACTIVE: mode fast is not available"), lines
    assert cli.main([]) == 2 and cli.main(["help"]) == 0 and cli.main(["bogus"]) == 2


# Kit stub that raises KitRefused or exits 1 for items in knobs.txt.
REFUSING_KIT_STUB = '''
import os, subprocess, sys
args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
item = os.path.basename(os.path.dirname(args[args.index("--output-path") + 1]))
class KitRefused(RuntimeError):
    pass
knobs = dict(line.split() for line in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "knobs.txt")).read().splitlines() if line.strip())
if item in knobs:
    if knobs[item] == "refuse":
        raise KitRefused("kit vTEST: the command names size '300m' but the model's embedding width says '150m'")
    sys.exit(1)  # Fail without writing scores.csv.
print("[e1-opt] KIT vTEST mode=eager size=300m gpu_type=h100 gpu=\\"x\\" num_warps=8 optimizations=1/1", flush=True)
{kernels_print}
rc = subprocess.call([sys.executable, "-m", "E1.tools.score", *args])
sys.exit(rc)
'''.replace("{kernels_print}", _stubs.KERNELS_PRINT)


def _refusing_box(monkeypatch, tmp_path, item: str, what: str = "refuse"):
    box = _stubs.setup_box(monkeypatch, tmp_path)
    _stubs.patch_pins_for_stub(monkeypatch, box["pins"], box["variant"], box["caches"])
    stub = tmp_path / "kit_score_stub.py"
    stub.write_text(REFUSING_KIT_STUB)
    (tmp_path / "knobs.txt").write_text(f"{item} {what}\n")
    monkeypatch.setattr(kit_score, "command", lambda python, tool_args, **kw: [python, str(stub), "--", *tool_args])
    return box


def _run_fresh(capsys, argv):
    stack._REPORT = None  # Clear `stack._REPORT` so each run in this process starts fresh.
    rc = cli.main(argv)
    out = capsys.readouterr()
    return rc, out.out.splitlines(), out.err


def test_an_item_the_kit_refuses_by_name_is_the_runs_refusal_exit_3(monkeypatch, tmp_path, capsys):
    box = _refusing_box(monkeypatch, tmp_path, "item_a")
    items = _stubs.write_items(str(tmp_path / "in"), names=("item_a",))
    out = str(tmp_path / "out")
    rc, lines, err = _run_fresh(
        capsys, ["score", "--variant", box["variant"], *_one(items, "item_a", out), "--det", "0"]
    )
    assert rc == cli.EXIT_NOT_ACTIVE, (lines, err)
    assert "KitRefused: kit vTEST: the command names size" in err
    na = [s for s in lines if report.RE_NOT_ACTIVE.match(s)]
    assert na == [
        "[e1-opt] NOT ACTIVE: kit vTEST: the command names size '300m' but the model's embedding width says '150m'"
    ], lines
    assert not os.path.exists(outputs.scores_path(out, "item_a"))
    x = _exit(lines)
    assert (x["complete"], x["rc"]) == ("0", "3"), lines[-1]


def test_a_failed_item_without_a_refusal_is_incomplete_exit_1_not_partial(monkeypatch, tmp_path, capsys):
    box = _refusing_box(monkeypatch, tmp_path, "item_b", what="fail")
    items = _stubs.write_items(str(tmp_path / "in"), names=("item_a", "item_b"))
    out = str(tmp_path / "out")
    rc, lines, err = _run_fresh(
        capsys, ["score", "--variant", box["variant"], *_one(items, "item_b", out), "--det", "0"]
    )
    assert rc == cli.EXIT_FAIL, (lines, err)
    assert not any(report.RE_NOT_ACTIVE.match(s) for s in lines)
    x = _exit(lines)
    assert (x["complete"], x["rc"]) == ("0", "1"), lines[-1]
    rc, lines, err = _run_fresh(
        capsys, ["score", "--variant", box["variant"], *_one(items, "item_a", out), "--det", "0"]
    )
    assert rc == cli.EXIT_OK, (lines, err)
    x = _exit(lines)
    assert (x["complete"], x["rc"]) == ("1", "0") and outputs.listing(outputs.scores_path(out, "item_a"))["n_rows"] == 3


def test_refusal_is_read_from_the_childs_stderr(monkeypatch, tmp_path, capsys):
    box = _refusing_box(monkeypatch, tmp_path, "only")
    items = _stubs.write_items(str(tmp_path / "in"), names=("only",))
    idir = tmp_path / "out" / "only"
    idir.mkdir(parents=True)
    cmd = kit_score.command(
        sys.executable,
        [
            "--model-name",
            "/snap/E1-300m",
            "--parent-path",
            os.path.join(items, "only", "parent.fasta"),
            "--mutants-path",
            os.path.join(items, "only", "mutants.fasta"),
            "--output-path",
            str(idir / "scores.csv"),
        ],
        det=0,
        variant=box["variant"],
        pins_path=stack.pins_path(),
    )
    rc, wall, kit_lines = kit_score.relay(cmd, _stubs.child_env(box), cwd=str(idir))
    err = capsys.readouterr().err
    assert (
        rc == 1
        and "KitRefused" in err
        and kit_score.refusal(kit_lines)
        == "kit vTEST: the command names size '300m' but the model's embedding width says '150m'"
    )
    assert kit_score.refusal(["[e1-opt] KIT vTEST mode=eager"]) is None and wall > 0


def test_kit_refused_name_is_the_kits_own_class():
    tree = _stubs.tree_or_skip()
    root = os.path.join(tree, "opt", "forward")
    if root not in sys.path:
        sys.path.insert(0, root)
    import ast

    # Read the kit modules' source, since importing them needs torch.
    src = open(os.path.join(root, "e1_engines", "e1", "kits", "eager", "__init__.py"), encoding="utf-8").read()
    assert "KitRefused = v1.KitRefused" in src
    v1src = ast.parse(open(os.path.join(root, "e1_engines", "e1", "kits", "v1", "__init__.py"), encoding="utf-8").read())
    assert any(isinstance(n, ast.ClassDef) and n.name == kit_score.KIT_REFUSED for n in ast.walk(v1src))
    assert kit_score.RE_KIT_REFUSED.match("e1_engines.e1.kits.v1.KitRefused: kit v2.0: x").group("reason") == "kit v2.0: x"
    assert (
        kit_score.RE_KIT_REFUSED.match("KitRefused: y").group("reason") == "y"
        and kit_score.RE_KIT_REFUSED.match("RuntimeError: KitRefused: y") is None
    )
