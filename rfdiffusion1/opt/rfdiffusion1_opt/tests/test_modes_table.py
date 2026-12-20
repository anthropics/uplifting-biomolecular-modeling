"""Tests for the mode table, its defaults and override handling."""

import argparse
import dataclasses
import inspect
import json
import os
import re

import pytest

from rfdiffusion1_opt import design, det, modes, registry, stack
from rfdiffusion1_opt.registry import KIT_BASE, LEVERS

OVERRIDE_FORMS = (
    ("defaults", None),
    ("no-traj-not-cautious", ["inference.write_trajectory=False", "inference.cautious=False"]),
)
DESIGN_ROUTE_FIXTURE = os.path.join(os.path.dirname(__file__), "design_route_resolutions.json")


def _read(kit, rel):
    return open(os.path.join(stack.kit_dir(kit), *rel.split("/")), encoding="utf-8").read()


def test_exact_flags_equal_the_documented_line_with_the_kits_whole_forward_graph():
    assert modes.K_LINE == "--fastpath chain_breaks,full_graph,rbf,msa_index --prep 1 --einsum-route 1 --fullgraph 1"
    assert not hasattr(modes, "DRIVER_COMMON")


def test_exact_row():
    r = modes.resolve("exact")
    assert r.levers == ("U1", "C1", "P", "E_einsum", "W1", "IO1") and not hasattr(r, "without")
    assert r.flags == tuple(modes.K_FLAGS) and r.env == {"RFD_PDBIO": "1"} and r.tier == 1 and r.attach == "driver"
    assert r.driver_chain == ((KIT_BASE, "drivers/rfd_bench.py"),)
    assert r.line == "RFD_PDBIO=1 <fast_inference>/drivers/rfd_bench.py " + modes.K_LINE
    assert [i for i, lv in LEVERS.items() if lv.switch[0] == "env"] == ["IO1", "T2"] and registry.env(
        modes.K_LEVERS
    ) == {"RFD_PDBIO": "1"}
    assert (
        LEVERS["IO1"].kit == registry.PKG
        and LEVERS["IO1"].tier == 1
        and os.path.isfile(os.path.join(os.path.dirname(modes.__file__), LEVERS["IO1"].kit_file))
    )


def test_off_row_is_stock():
    r = modes.resolve("off")
    assert r.levers == () and r.flags == () and r.env == {} and r.attach == "stock-cli" and r.tier is None


def test_one_mode_axis():
    assert set(registry.KIT_DIRS) == {registry.KIT_BASE, registry.KIT_SE3} and {
        k for k, _ in modes.MODES["exact"].driver_chain
    } == {registry.KIT_BASE}
    assert [f.name for f in dataclasses.fields(modes.Mode)] == [
        "name", "tier", "levers", "attach", "driver_chain", "flags", "env", "note",
    ]
    assert [f.name for f in dataclasses.fields(modes.Resolution)] == [
        "mode", "tier", "levers", "attach", "driver_chain", "flags", "env", "settings", "note", "served",
    ]
    assert list(inspect.signature(modes.resolve).parameters) == ["mode", "overrides", "served", "det"] and list(
        inspect.signature(modes.default_mode).parameters
    ) == ["served"]
    assert (
        design.UNSERVED_FMT == "{mode} mode does not support {reasons}. Use --mode off to run the original RFdiffusion."
        and not hasattr(design, "DECLINED_FMT")
    )


def test_fast_row():
    assert set(modes.MODES) == {"off", "exact", "fast"}
    r, e = modes.resolve("fast"), modes.resolve("exact")
    assert modes.TOLERANCE_LEVERS == ("T2", "K2", "TF32") and all(LEVERS[l].tier == 2 for l in modes.TOLERANCE_LEVERS)
    assert (
        r.levers == e.levers + modes.TOLERANCE_LEVERS == ("U1",) + modes.FAST_LEVERS
        and r.tier == 2
        and r.attach == "driver"
    )
    assert (
        r.flags == e.flags + ("--triton-ln", "1", "--tf32", "1") == tuple(modes.FAST_FLAGS)
        and r.driver_chain == e.driver_chain
    )
    assert r.env == {"RFD_PDBIO": "1", "RFD_SE3FAST": "t2"} and e.env == {"RFD_PDBIO": "1"}
    assert (
        e.line.startswith("RFD_PDBIO=1 <fast_inference>/")
        and r.line == "RFD_PDBIO=1 RFD_SE3FAST=t2 " + e.line[len("RFD_PDBIO=1 ") :] + " --triton-ln 1 --tf32 1"
    )
    assert modes.NUMERICS["exact"]["policy"] == "fp32_strict" and modes.NUMERICS["fast"]["policy"] == "tf32"
    assert (
        modes.numerics("fast")["matmul_tf32"] is True
        and modes.numerics("fast")["cudnn_tf32"] is True
        and modes.numerics("exact")["matmul_tf32"] is False
    )
    assert (
        LEVERS["T2"].kit == registry.KIT_SE3
        and LEVERS["T2"].tier == 2
        and LEVERS["T2"].evidence.startswith(r"^Optimization T2 \(Triton SE3 layer\) enabled: mode=t2")
    )
    assert (
        LEVERS["K2"].switch == ("flag", "--triton-ln", "1")
        and LEVERS["TF32"].switch == ("flag", "--tf32", "1")
        and LEVERS["TF32"].tier == 2
    )
    assert modes.MODE_NAMES == ("off", "exact", "fast") == tuple(modes.MODES)
    assert not hasattr(modes.Mode, "open")


def test_no_lever_subtraction():
    assert not hasattr(modes, "parse_without")
    assert "without" not in inspect.signature(modes.resolve).parameters and "without" not in [
        f.name for f in dataclasses.fields(modes.Resolution)
    ]
    assert modes.resolve("fast").levers == modes.resolve("exact").levers + modes.TOLERANCE_LEVERS


def test_default_mode_is_fast_on_every_route():
    assert modes.DEFAULT_MODE == "fast" and not hasattr(modes, "DEFAULT_ORDER")
    assert modes.default_mode() == modes.default_mode(served=True) == modes.default_mode(served=False) == "fast"
    assert modes.resolve(None).mode == "fast" and modes.resolve(None, served=True).mode == "fast"
    assert modes.resolve(None) == modes.resolve("fast") and modes.resolve(None, served=True) == modes.resolve(
        "fast", served=True
    )
    assert modes.DEFAULT_MODE_RULE == "fast is the default mode"
    assert (
        design.refusals(None, []) == []
        and design.refusals("exact", ["diffuser.partial_T=10"]) == []
        and design.refusals("off", ["inference.symmetry=C3"]) == []
    )
    assert design.refusals(None, ["inference.symmetry=C3"]) == design.refusals("fast", ["inference.symmetry=C3"]) != []


def test_unknown_mode():
    with pytest.raises(modes.ModeError, match="unknown mode"):
        modes.resolve("turbo")
    with pytest.raises(modes.ModeError, match="expected settings of the form KEY=VALUE"):
        modes.resolve("exact", overrides=["paper"])
    odd = [
        "paper",
        "--config-name=symmetry",
        "+inference.x=1",
        "~inference.cautious",
        "inference.write_trajectory=maybe",
    ]
    off = modes.resolve("off", overrides=odd)  # Mode `off` passes all arguments to upstream unchanged.
    assert off.settings == modes.Settings(tuple(odd), (), ()) and (
        off.settings.stock_overrides,
        off.settings.driver_flags,
        off.settings.compose_overrides,
    ) == (tuple(odd), (), ())
    for m in ("exact", "fast"):
        r = modes.resolve(m, overrides=["inference.final_step=5"])
        assert (
            r.settings.stock_overrides == ("inference.final_step=5",)
            and r.settings.compose_overrides[-1] == "inference.final_step=5"
        ), m
    with pytest.raises(modes.ModeError, match="must be True or False"):
        modes.resolve("exact", overrides=["inference.write_trajectory=maybe"])
    with pytest.raises(
        modes.ModeError, match=re.escape("inference.deterministic must be True or False, got 'sometimes'")
    ):
        modes.resolve("exact", overrides=["inference.deterministic=sometimes"])


def test_registry_switches_are_the_drivers_flags():
    src = _read(KIT_BASE, "drivers/rfd_bench.py")
    argflags = set(re.findall(r'add_argument\("(--[a-z0-9-]+)"', src))
    for lid in ("C1", "P", "E_einsum", "W1", "K2"):
        assert LEVERS[lid].switch[0] == "flag" and LEVERS[lid].switch[1] in argflags, lid
    assert set(LEVERS) == {"U1", "C1", "P", "E_einsum", "W1", "IO1", "T2", "K2", "TF32"} and all(
        lv.kit in registry.KIT_DIRS or lv.kit == registry.PKG for lv in LEVERS.values()
    )


def test_every_mode_lever_has_a_switch_and_a_class():
    for m, md in modes.MODES.items():
        for lid in md.levers:
            lv = LEVERS[lid]
            assert lv.switch and lv.class_4 in ("forward", "datapath", "serving", "orchestration"), lid
            if lv.class_4 == "forward":
                assert lv.tier in (1, 2) and lv.evidence, lid


def test_exact_is_tier_1_only():
    for lid in modes.MODES["exact"].levers:
        assert LEVERS[lid].tier in (1, None), lid


def test_config_carries_no_lever_switch():
    cfg = open(os.path.join(stack.tree_root(), "configs", "h100.env"), encoding="utf-8").read()
    switches = {lv.switch[1] for lv in LEVERS.values() if lv.switch[0] in ("flag", "env")}
    for s in switches | {
        "--fullgraph",
        "--triton-ln",
        "RFD_TRITON_LN",
        "RFD_PREP",
        "RFD_FASTPATH",
        "RFDIFFUSION1_OPT",
        "--det",
    }:
        rx = re.escape(s) + (r"\b" if s.startswith("--") else r"=")  # Flags match as tokens, variables as `NAME=`.
        assert not re.search(r"(^|[^A-Za-z0-9_-])" + rx, cfg, re.M), f"{s} in configs/h100.env"
    assert "MODEL_OPT=" in cfg


def test_upstream_knobs_pass_through():
    """Check how Hydra overrides reach upstream's CLI and the driver."""
    assert modes.settings_of() == modes.settings_of([], "stock-cli") == modes.Settings((), (), ())
    d = modes.settings_of(attach="driver")
    assert d.stock_overrides == () and d.driver_flags == ("--no-traj", "0")
    assert d.compose_overrides == (
        "inference.write_trajectory=True",
        "inference.cautious=True",
        "inference.deterministic=False",
    )
    assert modes.DRIVER_FIXED == ("inference.write_trajectory", "inference.cautious", "inference.deterministic")
    assert modes.UPSTREAM_DEFAULTS == {
        "inference.write_trajectory": "True",
        "inference.cautious": "True",
        "inference.deterministic": "False",
    }
    yaml = (
        open(os.path.join(stack.tree_root(), "stock", "src", "config", "inference", "base.yaml"), encoding="utf-8")
        .read()
        .splitlines()
    )
    lines = stack.pins()["cli_defaults"]["lines"]
    assert [lines[k] for k in modes.DRIVER_FIXED] == [13, 17, 21]
    assert (
        yaml[12].strip() == "write_trajectory: True"
        and yaml[16].strip() == "cautious: True"
        and yaml[20].strip() == "deterministic: False"
    )
    assert all(str(stack.pins()["cli_defaults"]["values"][k]) == modes.UPSTREAM_DEFAULTS[k] for k in modes.DRIVER_FIXED)
    k = modes.settings_of(["inference.write_trajectory=False", "inference.cautious=False"], "driver")
    assert k.stock_overrides == ("inference.write_trajectory=False", "inference.cautious=False") and k.driver_flags == (
        "--no-traj",
        "1",
    )
    assert (
        modes.settings_of(["inference.write_trajectory=False"]).stock_overrides == ("inference.write_trajectory=False",)
        and modes.settings_of(["inference.write_trajectory=False"]).driver_flags == ()
    )
    assert modes.settings_of(["inference.cautious=false"], "driver").compose_overrides == (
        "inference.write_trajectory=True",
        "inference.cautious=False",
        "inference.deterministic=False",
    )
    assert (
        modes.settings_of(attach="driver", det=True).compose_overrides[2]
        == "inference.deterministic=True"
        == det.SEED_OVERRIDE
    )
    # An explicit override takes precedence over `--det`.
    assert (
        modes.settings_of(["inference.deterministic=0"], "driver", det=True).compose_overrides[2]
        == "inference.deterministic=False"
    )
    assert modes.settings_of(["inference.deterministic=true"]).stock_overrides == ("inference.deterministic=true",)
    assert modes.settings_of(det=True) == modes.Settings((), (), ())
    typed = [
        "inference.input_pdb=/in/x.pdb",
        "contigmap.contigs=[A1-10/0 5-5]",
        "ppi.hotspot_res=[A1]",
        "inference.output_prefix=/o/p",
        "inference.num_designs=3",
        "inference.design_startnum=2",
        "inference.model_directory_path=/w",
        "inference.final_step=5",
        "inference.cautious=False",
        "denoiser.noise_scale_ca=0.5",
        "inference.ckpt_override_path=/w/x.pt",
    ]
    t = modes.settings_of(typed, "driver")
    assert t.compose_overrides == (
        "inference.write_trajectory=True",
        "inference.cautious=False",
        "inference.deterministic=False",
        "inference.final_step=5",
        "denoiser.noise_scale_ca=0.5",
        "inference.ckpt_override_path=/w/x.pt",
    )
    assert t.stock_overrides == tuple(typed) and set(modes.TARGET_KEYS) == {o.split("=", 1)[0] for o in typed[:7]}
    assert modes.settings_of(typed).stock_overrides == tuple(typed) and modes.settings_of(typed).compose_overrides == ()
    with pytest.raises(modes.ModeError, match="expected settings of the form KEY=VALUE"):
        modes.settings_of(["--config-name=symmetry"], "driver")
    t2 = modes.settings_of(
        [
            "+inference.x=1",
            "~ppi.hotspot_res",
            "++inference.cautious=False",
            "++inference.num_designs=3",
            "diffuser.partial_T=10",
        ],
        "driver",
    )
    assert t2.compose_overrides == (
        "inference.write_trajectory=True",
        "inference.cautious=False",
        "inference.deterministic=False",
        "+inference.x=1",
        "~ppi.hotspot_res",
        "diffuser.partial_T=10",
    )
    assert modes.settings_of(["--config-name", "symmetry", "+inference.x=1"]).stock_overrides == (
        "--config-name",
        "symmetry",
        "+inference.x=1",
    )
    src = _read(KIT_BASE, "drivers/rfd_bench.py")
    assert 'p.add_argument("--no-traj", type=int, default=1' in src


def test_table_rows():
    rows = modes.table()
    keys = {r["mode"] for r in rows}
    assert keys == set(modes.MODE_NAMES) and all(
        set(r)
        <= {"mode", "defined", "tier", "levers", "flags", "env", "attach", "driver_chain", "note", "fact", "served"}
        for r in rows
    )
    for r in rows:
        if r.get("served") and r["mode"] in modes.NOT_SERVED:
            assert r["defined"] is False and r["fact"], r
        else:
            assert r["defined"] is True and "fact" not in r, r
    assert [r["mode"] for r in rows if r.get("served") and r["defined"]] == ["exact", "fast"]
    assert set(modes.NOT_SERVED) == {"off"} and [r["mode"] for r in rows if r.get("served") and not r["defined"]] == [
        "off"
    ]


def test_dgl_backend_has_one_copy():
    for cfg_name in ("h100.env", "a100.env"):
        cfg = open(os.path.join(stack.tree_root(), "configs", cfg_name), encoding="utf-8").read()
        assert "DGLBACKEND=" not in cfg, cfg_name
    assert (
        stack.DGL_BACKEND == ("DGLBACKEND", "pytorch")
        and not hasattr(det, "DGL_BACKEND")
        and not hasattr(det, "driver_env")
    )
    from rfdiffusion1_opt.tests._stubs import H100

    env, _ = stack.driver_environment(modes.resolve("exact"), H100, environ={"PATH": "/usr/bin"})
    senv, _absent, _dropped = design.stock_environment({"PATH": "/usr/bin", "RFD_ROOT": "/opt/rfd", "WEIGHTS": "/w"})
    assert env["DGLBACKEND"] == senv["DGLBACKEND"] == "pytorch"
    pkg = os.path.dirname(modes.__file__)
    writers = sorted(
        f
        for f in os.listdir(pkg)
        if f.endswith(".py") and re.search(r"[\"']DGLBACKEND[\"']", open(os.path.join(pkg, f), encoding="utf-8").read())
    )
    assert writers == ["stack.py"], writers


def test_det_recipe_is_upstreams_seed_override_alone():
    """Check that `--det 1` adds only upstream's seed override."""
    drv = _read(KIT_BASE, "drivers/rfd_bench.py")
    assert '"inference.deterministic=True"' in drv and det.SEED_OVERRIDE == "inference.deterministic=True"
    assert det.LEVELS == (0, 1) and det.DEFAULT_LEVEL == 0 and set(det.LEVEL_WHAT) == {0, 1}
    assert (
        "not seeded" in det.LEVEL_WHAT[0]
        and det.SEED_OVERRIDE in det.LEVEL_WHAT[1]
        and det.SEED_KEY == "inference.deterministic"
    )
    assert (
        det.stock_overrides() == []
        and det.stock_overrides(False) == []
        and det.stock_overrides(True) == ["inference.deterministic=True"]
    )
    assert det.stock_overrides(True, typed=["inference.deterministic=False"]) == [] and det.stock_overrides(
        True, typed=("diffuser.T=25",)
    ) == [det.SEED_OVERRIDE]
    assert (
        modes.settings_of(attach="driver", det=True).compose_overrides[-1] == det.SEED_OVERRIDE
        and modes.settings_of(attach="driver").compose_overrides[-1] == "inference.deterministic=False"
    )
    public = {
        n
        for n in dir(det)
        if not n.startswith("_") and n not in ("annotations", "List", "Optional", "Sequence", "Tuple", "Dict")
    }
    assert public == {
        "SEED_OVERRIDE",
        "SEED_KEY",
        "HOST_CLASS_RULE",
        "LEVELS",
        "DEFAULT_LEVEL",
        "LEVEL_WHAT",
        "stock_overrides",
    }, public
    assert "the same kind of CPU" in det.HOST_CLASS_RULE
    yaml = (
        open(os.path.join(stack.tree_root(), "stock", "src", "config", "inference", "base.yaml"), encoding="utf-8")
        .read()
        .splitlines()
    )
    assert yaml[20].strip() == "deterministic: False"


def test_numerics_words():
    from rfdiffusion1_opt.modes import NUMERICS, MODE_NAMES, numerics
    from rfdiffusion1_opt.report import numerics_words, _kv

    assert set(NUMERICS) <= set(MODE_NAMES) and NUMERICS["off"] == {"policy": "untouched"}
    assert (
        _kv(numerics_words(numerics("exact")))
        == "numerics=fp32_strict numerics_source=declared matmul=highest matmul_tf32=off cudnn_tf32=off autocast=none"
    )
    assert _kv(numerics_words(numerics("off"))) == "numerics=untouched numerics_source=declared"
    rec = {"param_dtype": "torch.float32", "allow_tf32_matmul": False, "cudnn_tf32": False, "autocast_enabled": False}
    n = numerics("exact", rec)
    assert n["source"] == "torch" and n["mismatch"] == [] and "numerics_mismatch" not in numerics_words(n)
    n = numerics("exact", dict(rec, cudnn_tf32=True, allow_tf32_matmul=True, param_dtype="torch.float16"))
    assert (
        n["mismatch"] == ["matmul_tf32", "cudnn_tf32", "dtype"]
        and numerics_words(n)["numerics_mismatch"] == "matmul_tf32,cudnn_tf32,dtype"
    )
    src = open(os.path.join(stack.kit_dir(KIT_BASE), "drivers", "rfd_bench.py"), encoding="utf-8").read()
    assert src.count("allow_tf32 = bool(args.tf32)") == 2


def test_help_lists_exactly_the_shipped_modes(monkeypatch, capsys):
    from rfdiffusion1_opt import cli
    from rfdiffusion1_opt.tests._stubs import good_box

    subs = next(a for a in cli.build_parser()._actions if isinstance(a, argparse._SubParsersAction)).choices
    with_mode = {verb: [a for a in sp._actions if "--mode" in a.option_strings] for verb, sp in subs.items()}
    assert {v for v, acts in with_mode.items() if acts} == set(cli.VERBS)
    for verb, acts in with_mode.items():
        for a in acts:
            assert a.help.startswith("one of off, exact, fast ") and "or else fast" in a.help and a.choices is None, (
                verb,
                a.help,
            )
    assert "[--mode off|exact|fast]" in cli.__doc__.splitlines()[0]
    assert {o for sp in subs.values() for a in sp._actions for o in a.option_strings} == {
        "-h", "--help", "--mode", "--out_dir", "--pack", "--det", "--dry-run", "--json",
    }
    assert {o for a in subs["design"]._actions for o in a.option_strings} == {
        "-h",
        "--help",
        "--mode",
        "--pack",
        "--det",
        "--dry-run",
    }
    assert modes.resolve("fast").levers[-3:] == modes.TOLERANCE_LEVERS
    good_box(monkeypatch)
    rep = stack.activate("fast", [], dry_run=True)
    assert (
        rep["reason"] is None
        and rep["mode"] == "fast"
        and not rep.get("would_refuse")
        and "requested" not in rep
        and "fallback" not in rep
    )
    stack.reset_for_tests()
    monkeypatch.setenv("RFDIFFUSION1_OPT", "fast")
    rep = stack.activate(None, [], dry_run=True)
    assert rep["reason"] is None and rep["mode"] == "fast"
    stack.reset_for_tests()
    monkeypatch.delenv("RFDIFFUSION1_OPT")
    import rfdiffusion1_opt

    rep = rfdiffusion1_opt.enable("fast")
    assert (
        rep["active"]
        and rep["mode"] == "fast"
        and list(inspect.signature(rfdiffusion1_opt.enable).parameters) == ["mode", "overrides", "strict", "trigger"]
    )
    stack.reset_for_tests()
    capsys.readouterr()
    assert cli.main(["check", "--mode", "turbo"]) == 3
    err = capsys.readouterr().err
    assert (
        err.startswith("[rfdiffusion1-opt] NOT ACTIVE: unknown mode 'turbo' (expected off|exact|fast)")
        and "(mode=turbo)" in err
        and err.count("NOT ACTIVE") == 1
    ), err
    stack.reset_for_tests()
    capsys.readouterr()
    assert cli.main(["check", "--mode", "fast"]) == 0
    assert "[rfdiffusion1-opt] DRY-RUN mode=fast attach=driver tier=2 " in capsys.readouterr().err
    stack.reset_for_tests()


def _render_design_routes() -> dict:
    """Render mode resolutions and defaults for comparison with the JSON fixture."""
    out = {}
    for m in modes.MODE_NAMES:
        for sname, ov in OVERRIDE_FORMS:
            r = modes.resolve(m, ov)
            assert not r.served, (m, sname)
            d = dataclasses.asdict(r)
            d["settings"] = {
                "driver_flags": list(r.settings.driver_flags),
                "stock_overrides": list(r.settings.stock_overrides),
                "compose_overrides": list(r.settings.compose_overrides),
            }
            out[f"{m}/{sname}"] = d
    out["DEFAULT_MODE_RULE"] = modes.DEFAULT_MODE_RULE
    out["default"] = modes.default_mode()
    out["default_served"] = modes.default_mode(True)
    out["NOT_SERVED"] = dict(modes.NOT_SERVED)
    out["NUMERICS"] = modes.NUMERICS
    return json.loads(json.dumps(out, sort_keys=True, default=list))


def test_design_route_resolutions_are_the_locked_ones():
    want = json.load(open(DESIGN_ROUTE_FIXTURE, encoding="utf-8"))
    got = _render_design_routes()
    assert sorted(got) == sorted(want)
    for key in sorted(want):
        assert got[key] == want[key], key


def test_the_served_line_moves_no_design_route_byte():
    d, s = modes.resolve("exact"), modes.resolve("exact", served=True)
    assert (s.levers, s.env, s.tier, s.attach, s.settings, s.driver_chain) == (
        d.levers,
        d.env,
        d.tier,
        d.attach,
        d.settings,
        d.driver_chain,
    )
    assert s.flags == d.flags and modes.serve_flags("exact") == () and s.line == d.line
    assert s.note.startswith(d.note + "; run by several workers") and (s.served, d.served) == (True, False)
