"""Tests for MODEL_OPT_LEVERS_OFF, which disables the named optimizations in a mode."""

import os

import pytest

from af3_torch_opt import big, cli, modes, registry, report, stack

ENV = modes.ENV_LEVERS_OFF


def test_the_switch_is_the_lines_word():
    assert ENV == "MODEL_OPT_LEVERS_OFF" and registry.LEVERS_OFF == "levers_off"
    assert modes.levers_off({}) == () and modes.levers_off({ENV: ""}) == () and modes.levers_off({ENV: " , "}) == ()
    assert modes.levers_off({ENV: " stepgraph , dtk,stepgraph"}) == ("stepgraph", "dtk")
    names = modes.kit_lever_names()
    assert set(names) == set(l for v in modes.kit_lever_sets().values() for l in v) | set(registry.LEVERS) | set(
        big.LEVER_ORDER
    )
    assert {
        "stepgraph",
        "hoist",
        "dtk",
        "template_dedupe",
        "canonical_noise",
        "graph_drop",
        "expandable_segments",
    } <= set(names)


@pytest.mark.parametrize("mode", ["exact", "fast"])
def test_stepgraph_off_removes_it_and_names_it(mode, monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    base = modes.resolve(mode)
    assert "stepgraph" in base["levers"] and base["levers_off"] == ()
    monkeypatch.setenv(ENV, "stepgraph")
    r = modes.resolve(mode)
    assert "stepgraph" not in r["levers"] and r["levers_off"] == ("stepgraph",)
    assert r["levers"] == tuple(l for l in base["levers"] if l != "stepgraph")
    assert (r["package_levers"], r["dtk"], r["padding"], r["fastnn"], r["lever_set"]) == (
        base["package_levers"],
        base["dtk"],
        base["padding"],
        base["fastnn"],
        base["lever_set"],
    )
    assert modes.resolve(mode, environ={ENV: "stepgraph"}) == r


def test_big_drops_stepgraph(monkeypatch):
    """Check `big` mode's optimization list with and without MODEL_OPT_LEVERS_OFF."""
    monkeypatch.delenv(ENV, raising=False)
    r = modes.resolve("big")
    assert (
        "stepgraph" not in r["levers"]
        and "hoist" in r["levers"]
        and big.GRAPH_DROP_MIN_TOKENS == 0
        and "--graph-drop-tokens" not in big.forward_argv(r["big"])
    )
    monkeypatch.setenv(ENV, "hoist")
    r = modes.resolve("big")
    assert (
        "stepgraph" not in r["levers"]
        and "hoist" not in r["levers"]
        and r["levers_off"] == ("hoist",)
        and r["big"]["levers"] == list(big.LEVER_ORDER)
    )
    monkeypatch.setenv(ENV, "stepgraph")
    with pytest.raises(modes.LeversOffRefused, match="mode 'big' does not use stepgraph .*turn off hoist"):
        modes.resolve("big")
    monkeypatch.setenv(ENV, "graph_drop,expandable_segments")
    r = modes.resolve("big")
    assert (
        "stepgraph" in r["levers"]
        and "hoist" not in r["levers"]
        and r["levers_off"] == ("graph_drop", "expandable_segments")
    )
    assert r["big"]["levers"] == [l for l in big.LEVER_ORDER if l not in ("graph_drop", "expandable_segments")] and r[
        "big"
    ]["disabled"] == ["graph_drop", "expandable_segments"]
    assert "--alloc" not in big.forward_argv(r["big"])


def test_package_lever_and_dtk_off(monkeypatch):
    monkeypatch.setenv(ENV, "template_dedupe")
    assert (
        modes.resolve("exact")["package_levers"]
        == (
            "dev_scalars", "tri_layout", "ln_rows", "attn_layout", "gate_fuse", "castcache", "prefetch", "write_behind",
            "autotune_cache", "feat_par",
        )
        and modes.resolve("exact")["levers"] == registry.EXACT
    )
    monkeypatch.setenv(ENV, "dtk,canonical_noise,compile")
    r = modes.resolve("fast")
    assert (
        r["dtk"] is False
        and r["package_levers"]
        == (
            "template_dedupe", "dev_scalars", "tri_layout", "ln_rows", "attn_layout", "gate_fuse", "prefetch",
            "write_behind", "autotune_cache", "feat_par",
        )
        and "compile" not in r["levers"]
        and r["padding"] == "kernel_tile"
    )


@pytest.mark.parametrize(
    "mode,value,words",
    [
        ("fast", "turbo", "unknown optimization: turbo"),
        ("fast", "stepgraph,turbo", "unknown optimization: turbo"),
        ("exact", "bf16w", "mode 'exact' does not use bf16w"),
        ("fast", "hoist", "turn off stepgraph"),
        ("off", "stepgraph", "mode 'off' does not use stepgraph"),
    ],
)
def test_refused_by_name(mode, value, words, monkeypatch):
    monkeypatch.setenv(ENV, value)
    with pytest.raises(modes.LeversOffRefused) as ei:
        modes.resolve(mode)
    assert words in str(ei.value) and f"{ENV}={','.join(modes.levers_off())}" in str(ei.value)
    assert isinstance(ei.value, modes.UnsupportedMode)


def test_check_and_pred_lines(box, capsys, monkeypatch):
    import json
    from .conftest import stub_calls

    monkeypatch.delenv(ENV, raising=False)
    assert cli.main(["check", "--mode", "exact"]) == 0
    err = capsys.readouterr().err
    assert "levers_off" not in err and err.rstrip().endswith(
        " "
        "package=template_dedupe,dev_scalars,tri_layout,ln_rows,attn_layout,gate_fuse,castcache,prefetch,write_behind,autotune_cache,feat_par "
        "padding=none compile=off:mode"
    ), err
    monkeypatch.setenv(ENV, "stepgraph")
    assert cli.main(["check", "--mode", "exact"]) == 0
    err = capsys.readouterr().err
    assert " ACTIVE mode=exact lever_set=exact levers=glu_proj+trimul_exact dtk=0 " in err and err.rstrip().endswith(
        " "
        "package=template_dedupe,dev_scalars,tri_layout,ln_rows,attn_layout,gate_fuse,castcache,prefetch,write_behind,autotune_cache,feat_par "
        "padding=none compile=off:mode levers_off=stepgraph"
    ), err
    rep = stack.check("exact")
    assert (
        rep["levers_off"] == ["stepgraph"]
        and rep["levers"] == ["glu_proj", "trimul_exact"]
        and json.loads(json.dumps(rep))["levers_off"] == ["stepgraph"]
    )
    inp = os.path.join(str(box["tmp"]), "in")
    os.makedirs(inp, exist_ok=True)
    with open(os.path.join(inp, "tiny.json"), "w") as fh:
        json.dump({"name": "tiny", "sequences": [], "modelSeeds": [1]}, fh)
    for mode in ("exact", "fast"):
        assert (
            cli.main(
                [
                    "pred",
                    "--mode",
                    mode,
                    "--json_path",
                    os.path.join(inp, "tiny.json"),
                    "--output_dir",
                    str(box["tmp"] / f"out_{mode}"),
                ]
            )
            == 0
        )
        err = capsys.readouterr().err
        act = next(l for l in err.splitlines() if " ACTIVE mode=" in l)
        assert act.endswith(" levers_off=stepgraph") and "+stepgraph" not in act and "=stepgraph+" not in act, act
        fwd = [c for c in stub_calls(box) if c and os.path.basename(c[1]) == "forward.py"][-1]
        assert "stepgraph" not in fwd[fwd.index("--levers") + 1].split(","), fwd
        lever = next(l for l in err.splitlines() if " LEVER name=stepgraph " in l)
        assert " state=off " in lever and " reason=levers_off " in lever, lever
        assert " PARTIAL " not in err and " STOCK census=present " not in err and " partial=none " in err, err
        man = cli.last_run()
        assert man["activation"]["levers_off"] == ["stepgraph"] and man["partial"] is None
    env = stack.model_process_env({"AF3_TORCH_OPT": "fast", ENV: "stepgraph", "HOME": "/x"})
    assert env[ENV] == "stepgraph" and "AF3_TORCH_OPT" not in env
    monkeypatch.setenv(ENV, "warp_drive")
    assert (
        cli.main(["check", "--mode", "fast"]) == cli.EXIT_USAGE == 2
        and "unknown optimization: warp_drive" in capsys.readouterr().err
    )
    assert (
        cli.main(
            [
                "pred",
                "--mode",
                "fast",
                "--json_path",
                os.path.join(inp, "tiny.json"),
                "--output_dir",
                str(box["tmp"] / "out_x"),
            ]
        )
        == 2
    )
    assert "unknown optimization: warp_drive" in capsys.readouterr().err
