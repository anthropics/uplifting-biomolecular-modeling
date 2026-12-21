"""Tests for design runs: case files, rejected overrides, driver logs and manifests."""

import json
import os
import re
import sys
import tempfile

import pytest

from opt_core.oom import is_oom
from rfdiffusion1_opt import design, det, modes, report, stack, upstream_args, warm
from rfdiffusion1_opt.manifest import SCHEMA
from rfdiffusion1_opt.registry import KIT_BASE, LEVERS
from rfdiffusion1_opt.tests._stubs import EXACT_EVIDENCE, fake_driver_source, good_box, write_case_outputs

TREE = stack.tree_root()
PKG = os.path.join(TREE, "opt", "rfdiffusion1_opt")
FORWARD = os.path.join(TREE, "opt", "forward")
# Modules whose capture fallback must re-raise out-of-memory errors.
CAPTURE_REROUTE_SITES = ("fast_inference/drivers/rfd_fullgraph.py",)
PUB = os.path.join(stack.kit_dir(KIT_BASE), "tests", "cases_public.json")


def run_cases(cases_path, out_dir, mode, overrides=None, *, num_designs=None, **kw):
    """Run design.run over the cases in a cases file."""
    return design.run(mode, overrides, cases=warm.load_cases(cases_path, num_designs), out_dir=out_dir, **kw)


@pytest.fixture(autouse=True)
def _reset():
    stack.reset_for_tests()
    report.reset_for_tests()
    yield
    stack.reset_for_tests()
    report.reset_for_tests()


def test_public_cases_are_repointed_in_the_packages_copy():
    p = PUB
    raw = json.load(open(p))
    assert raw[0]["pdb"] == "../inputs_public/insulin_target.pdb" and not any(os.path.isabs(c["pdb"]) for c in raw)
    cases = warm.load_cases(p)
    assert len(cases) == len(raw) and all(os.path.isfile(c["pdb"]) for c in cases)
    assert cases[0]["pdb"] == os.path.join(stack.kit_dir(KIT_BASE), "inputs_public", "insulin_target.pdb")
    assert json.load(open(p)) == raw
    assert all("extra" not in c and "prefix" not in c for c in cases)
    import inspect

    assert list(inspect.signature(warm.load_cases).parameters) == ["path", "num_designs", "input_dirs"]
    assert [c["num_designs"] for c in warm.public_cases()] == [1] * len(raw) and warm.PUBLIC_CASES == (
        KIT_BASE,
        "tests/cases_public.json",
    )
    assert not hasattr(design, "load_cases") and list(inspect.signature(design.run).parameters)[:2] == [
        "mode",
        "overrides",
    ]


def test_a_case_with_per_case_overrides_is_refused_by_name(tmp_path):
    """Check that a case with per-case overrides is rejected."""
    base = json.load(open(PUB))[0]
    stray = tmp_path / "stray.json"
    stray.write_text(json.dumps([dict(base, extra=["diffuser.T=25"])]))
    with pytest.raises(design.DesignError, match=re.escape("case pub_ins_195: 'extra' is not supported")):
        warm.load_cases(str(stray))
    empty = tmp_path / "empty_extra.json"
    empty.write_text(json.dumps([dict(base, extra=[])]))
    assert "extra" not in warm.load_cases(str(empty))[0]


def test_case_validation(tmp_path):
    good = {
        "name": "a",
        "pdb": "insulin_target.pdb",
        "contigs": "[A1-115/0 80-80]",
        "hotspots": "[A59]",
        "num_designs": 2,
    }
    f = tmp_path / "c.json"
    f.write_text(json.dumps([good, dict(good, name="a")]))
    with pytest.raises(design.DesignError, match="unique"):
        warm.load_cases(str(f))
    f.write_text(json.dumps([dict(good, name="bad name")]))
    with pytest.raises(design.DesignError, match="must be unique and match"):
        warm.load_cases(str(f))
    f.write_text(json.dumps([{"name": "a"}]))
    with pytest.raises(
        design.DesignError, match=re.escape("expected the keys ('name', 'pdb', 'contigs', 'num_designs')")
    ):
        warm.load_cases(str(f))
    f.write_text(json.dumps([dict(good, pdb="/nowhere/none.pdb")]))
    with pytest.raises(design.DesignError, match="input PDB not found"):
        warm.load_cases(str(f))
    f.write_text("{}")
    with pytest.raises(design.DesignError, match="expected a non-empty JSON list of cases"):
        warm.load_cases(str(f))
    f.write_text(json.dumps([dict(good, startnum=5)]))
    c = warm.load_cases(str(f), num_designs=5)
    assert (
        c[0]["num_designs"] == 5 and c[0]["startnum"] == 5 and c[0]["pdb"].endswith("inputs_public/insulin_target.pdb")
    )
    nohot = {k: v for k, v in good.items() if k != "hotspots"}
    f.write_text(json.dumps([nohot, dict(nohot, name="b", hotspots=""), dict(nohot, name="c", hotspots=None)]))
    assert [x["hotspots"] for x in warm.load_cases(str(f))] == [design.NULL] * 3 == ["null"] * 3
    assert warm.CASE_KEYS == ("name", "pdb", "contigs", "num_designs")


HYDRA_CASE = [
    "contigmap.contigs=[A1-115/0 80-80]",
    "ppi.hotspot_res=[A59,A83,A91]",
    "inference.num_designs=2",
    "inference.design_startnum=3",
]


def _hydra(tmp_path, prefix, *more):
    pdb = os.path.join(stack.kit_dir(KIT_BASE), "inputs_public", "insulin_target.pdb")
    return [f"inference.input_pdb={pdb}", f"inference.output_prefix={prefix}", *HYDRA_CASE, *more]


def test_hydra_form_is_one_case_at_the_typed_prefix(tmp_path, monkeypatch):
    ov = _hydra(tmp_path, tmp_path / "run" / "samples" / "binder")
    cases, out_dir = design.prepare(ov)
    assert len(cases) == 1 and out_dir == str(tmp_path / "run" / "samples")
    c = cases[0]
    assert (c["name"], c["prefix"], c["num_designs"], c["startnum"], c["hotspots"]) == (
        "binder",
        str(tmp_path / "run" / "samples" / "binder"),
        2,
        3,
        "[A59,A83,A91]",
    ) and "extra" not in c
    assert c["startnum_compose"] == "3"
    assert c["pdb"].endswith("inputs_public/insulin_target.pdb") and c["contigs"] == "[A1-115/0 80-80]"
    import inspect

    assert list(inspect.signature(design.prepare).parameters) == ["overrides"]
    monkeypatch.chdir(tmp_path)
    rel, out_rel = design.prepare(_hydra(tmp_path, "x")[0:1] + HYDRA_CASE[:1])
    assert (
        rel[0]["prefix"] == str(tmp_path / "samples" / "design")
        and rel[0]["name"] == "design"
        and out_rel == str(tmp_path / "samples")
    )
    # Defaults from upstream's base.yaml.
    assert (rel[0]["num_designs"], rel[0]["startnum"], rel[0]["hotspots"]) == (10, 0, "null")
    assert rel[0]["startnum_compose"] is None and upstream_args.TARGET_DEFAULTS == {
        "inference.num_designs": 10,
        "inference.design_startnum": 0,
        "inference.output_prefix": "samples/design",
    }
    with pytest.raises(design.UsageError, match="no target"):
        design.prepare(["inference.num_designs=3"])
    with pytest.raises(design.UsageError, match="no target"):
        design.prepare(None)
    for typed in (
        ["inference.num_designs=3"],
        ["inference.input_pdb=x.pdb"],
        ["contigmap.contigs=[A1-10/0 5-5]"],
        ["inference.output_prefix=/o/p"],
        ["inference.design_startnum=2", "diffuser.T=25"],
    ):
        with pytest.raises(design.UsageError, match=re.escape("warm uses its own example targets")):
            warm.public_cases(typed)
    ok = warm.public_cases(
        ["inference.model_directory_path=/models/w", "inference.final_step=5", "inference.write_trajectory=False"],
        num_designs=7,
    )
    assert {c["num_designs"] for c in ok} == {7}
    res = warm.run("exact", str(tmp_path / "w"), ["inference.num_designs=3"])
    assert res["rc"] == 2 and res["status"] == "usage" and "warm uses its own example targets" in res["reason"]
    rc, man = design.run("exact", ["inference.num_designs=3"])
    assert rc == design.EXIT_USAGE == 2 and man == {
        "status": "usage",
        "reason": (
            "no target was given. Pass RFdiffusion's settings, such as inference.input_pdb=FILE and "
            "'contigmap.contigs=[...]'."
        ),
    }
    existing = tmp_path / "prev" / "d"
    # With design_startnum=-1, upstream continues after the highest existing index.
    write_case_outputs("", "", [0, 1, 4], prefix=str(existing))
    nxt, _ = design.prepare(_hydra(tmp_path, existing)[:2] + HYDRA_CASE[:1] + ["inference.design_startnum=-1"])
    assert nxt[0]["startnum"] == 5 and upstream_args.existing_indices(str(existing)) == [0, 1, 4]


def test_read_evidence(tmp_path):
    log = tmp_path / "run.log"
    log.write_text(
        "STACK torch 2.4.0\n"
        "Optimization C1 (cached constants) enabled: ['chain_breaks', 'full_graph', 'rbf', 'msa_index']\n"
        "Optimization E_einsum (faster einsum) enabled: {'active': True}\n"
        "Optimization W1 (CUDA graphs) enabled: True\n"
        "Optimization P (faster preprocessing) enabled: True\n"
        "Optimization IO1 (faster PDB writer) enabled: True\n"
    )
    ev = design.read_evidence(str(log), list(modes.resolve("exact").levers))
    assert ev["applied"] == ["C1", "P", "E_einsum", "W1", "IO1"] and ev["missing"] == [] and ev["forbidden"] == []
    log.write_text(
        "Optimization C1 (cached constants) enabled: []\n"
        "REFUSED: fullgraph needs dgl>=2.0\n"
        "Optimization W1 (CUDA graphs) enabled: False\n"
    )
    ev = design.read_evidence(str(log), list(modes.resolve("exact").levers))
    assert ev["applied"] == ["C1"] and ev["missing"] == ["P", "E_einsum", "W1", "IO1"] and len(ev["forbidden"]) == 1
    log.write_text(
        "Optimization C1 (cached constants) enabled: ['chain_breaks']\n"
        "Optimization P (faster preprocessing) enabled: True\n"
        "Optimization E_einsum (faster einsum) enabled: {}\n"
        "Optimization W1 (CUDA graphs) enabled: True\n"
        "Optimization IO1 (faster PDB writer) enabled: True\n"
        "Optimization T2 (Triton SE3 layer) enabled: mode=t2 scope=all se3_fn=se3_dense_forward_triton triton=1\n"
        "Optimization K2 (Triton LayerNorm) enabled: True\n"
        "{\n"
        " \"tag\": \"run\",\n"
        " \"tf32\": true,\n"
        " \"torch\": \"2.4.0\"\n"
        "}\n"
    )
    ev = design.read_evidence(str(log), list(modes.resolve("fast").levers))
    assert ev["missing"] == [] and ev["applied"][-2:] == ["K2", "TF32"], ev
    log.write_text("{\n \"tf32\": false,\n}\nOptimization K2 (Triton LayerNorm) enabled: False\n")
    ev = design.read_evidence(str(log), ["K2", "TF32"])
    assert ev["applied"] == [] and ev["missing"] == ["K2", "TF32"]


def test_evidence_regexes_match_the_drivers_print_lines():
    src = open(os.path.join(stack.kit_dir(KIT_BASE), "drivers", "rfd_bench.py"), encoding="utf-8").read()
    for lid, needle in (
        ("C1", "print('Optimization C1 (cached constants) enabled:', FAST"),
        ("P", 'print("Optimization P (faster preprocessing) enabled:"'),
        ("E_einsum", 'print("Optimization E_einsum (faster einsum) enabled:"'),
        ("K2", 'print("Optimization K2 (Triton LayerNorm) enabled:"'),
        ("W1", 'print("Optimization W1 (CUDA graphs) enabled:"'),
        ("TF32", "tf32=bool(args.tf32)"),
        ("TF32", "print(json.dumps(manifest, indent=1), flush=True)"),
    ):
        assert needle in src, (lid, needle)
    import re as _re

    assert _re.search(LEVERS["TF32"].evidence, ' "tf32": true,', _re.M) and not _re.search(
        LEVERS["TF32"].evidence, ' "tf32": false,', _re.M
    )
    assert _re.search(
        LEVERS["W1"].evidence, "Optimization W1 (CUDA graphs) enabled: True (2 graphs)"
    ) and not _re.search(LEVERS["W1"].evidence, "Optimization W1 (CUDA graphs) enabled: False")


def test_exit_tally(tmp_path, capsys):
    t = tmp_path / "run_timings.json"
    t.write_text(json.dumps({"fullgraph_final": {"n_replay": 1750, "n_capture": 2}, "prep_final": {"hits": 34}}))
    log = tmp_path / "run.log"
    log.write_text("Optimization C1 (cached constants) enabled: ['chain_breaks']\n")
    report.add_tally_source("run", str(t), str(log))
    line = report.exit_tally_line(pid=1)
    assert (
        line.startswith("[rfdiffusion1-opt] EXIT pid=1 source=driver-files run:")
        and "fullgraph_final={n_replay=1750,n_capture=2}" in line
        and "prep_final={hits=34}" in line
    )
    report.reset_for_tests()
    assert "no optimized run was started" in report.exit_tally_line(pid=1)


def test_dry_run_pass(monkeypatch, tmp_path, capsys):
    good_box(monkeypatch)
    p = os.path.join(stack.kit_dir(KIT_BASE), "tests", "cases_public.json")
    rc, man = run_cases(p, str(tmp_path / "out"), "exact", tag="t", dry_run=True, python="python")
    assert rc == 0 and man["status"] == "dry-run" and man["driver_cmd"][0] == "python"
    assert (
        " ".join(man["driver_cmd"]).count(modes.K_LINE) == 1
        and man["env_row"] == {"RFD_PDBIO": "1"}
        and "--compose" not in man["driver_cmd"]
    )
    assert man["driver_cmd"][3:9] == [
        "--fixed",
        "inference.write_trajectory=True",
        "--fixed",
        "inference.cautious=True",
        "--fixed",
        "inference.deterministic=False",
    ]
    assert (
        man["det"] == 0
        and man["compose_overrides"]
        == ["inference.write_trajectory=True", "inference.cautious=True", "inference.deterministic=False"]
        and "declined" not in man
    )
    assert man["schema"] == "rfdiffusion1_opt.manifest/2" and not {"recipe", "host", "recipe_line"} & set(man)
    assert man["weights"] == {"dir": "/models/rfdiffusion", "files": {}}
    assert not (tmp_path / "out").exists()
    rc, man_d = run_cases(p, str(tmp_path / "out_d"), "exact", tag="t", dry_run=True, python="python", det_flag=True)
    assert rc == 0 and man_d["det"] == 1 and man_d["driver_cmd"][7:9] == ["--fixed", "inference.deterministic=True"]
    rc, man_o = run_cases(p, str(tmp_path / "out2"), "off", dry_run=True, python="python")
    assert (
        rc == 0
        and len(man_o["stock_cmds"]) == len(man_o["cases"])
        and man_o["stock_cmds"][0][1:4] == ["-s", "-m", "rfdiffusion1_opt.stock_cli"]
    )
    assert (
        det.SEED_OVERRIDE not in man_o["stock_cmds"][0]
        and man_o["compose_overrides"] == []
        and man_o["driver_fixed"] is None
    )
    rc, man_od = run_cases(p, str(tmp_path / "out3"), "off", dry_run=True, python="python", det_flag=True)
    assert rc == 0 and all(cmd.count(det.SEED_OVERRIDE) == 1 for cmd in man_od["stock_cmds"]) and man_od["det"] == 1
    ov = _hydra(tmp_path, tmp_path / "run" / "binder")
    rc, man_h = design.run("exact", ov, tag="t", dry_run=True, python="python")
    assert (
        rc == 0
        and man_h["out_dir"] == str(tmp_path / "run")
        and man_h["cases"][0]["prefix"] == str(tmp_path / "run" / "binder")
        and man_h["mode"] == "exact"
    )
    assert man_h["overrides"] == ov and man_h["compose_overrides"] == [
        "inference.write_trajectory=True",
        "inference.cautious=True",
        "inference.deterministic=False",
    ]
    assert not any(t.startswith("--compose") for t in man_h["driver_cmd"])
    rc, man_ho = design.run("off", ov, dry_run=True, python="python")
    i = man_ho["stock_cmds"][0].index("--")
    assert rc == 0 and man_ho["stock_cmds"][0][i + 1 :] == ov + ["inference.model_directory_path=/models/rfdiffusion"]
    assert man_ho["stock_cmds"][0][man_ho["stock_cmds"][0].index("--proof-json") + 1] == str(
        tmp_path / "run" / "stock_env_proof.json"
    )


UNSERVED_TAIL = ". Use --mode off to run the original RFdiffusion."


def test_a_request_the_kit_line_cannot_serve_is_refused_by_name(monkeypatch, tmp_path, capsys):
    """Check that `design.run` rejects unsupported overrides outside mode `off`."""
    from rfdiffusion1_opt import serve

    good_box(monkeypatch)
    ov = _hydra(tmp_path, tmp_path / "run" / "binder")
    cases = (
        (["inference.symmetry=C3"], ["symmetric oligomers [inference.symmetry=C3]"]),
        (["--config-name", "symmetry"], ["the config file symmetry.yaml [--config-name symmetry]"]),
        (["-cn", "symmetry", "--resolve"], ["the config file symmetry.yaml [-cn symmetry]", "Hydra flag [--resolve]"]),
        (["--cfg", "job"], ["Hydra flag [--cfg job]"]),
        (["inference.cyclic=True", "inference.cyc_chains=a"], ["cyclic peptides [inference.cyclic=True]"]),
        (
            ["scaffoldguided.scaffoldguided=True", "scaffoldguided.scaffold_dir=/s"],
            ["fold-conditioned design [scaffoldguided.scaffoldguided=True]"],
        ),
        (
            ["contigmap.inpaint_seq=[A1-10]", "contigmap.provide_seq=[5-9]"],
            [
                "sequence inpainting [contigmap.inpaint_seq=[A1-10]]",
                "sequence inpainting [contigmap.provide_seq=[5-9]]",
            ],
        ),
        (
            ["diffuser.T=25", "++model.n_main_block=8"],
            [
                "changes to the noise schedule [diffuser.T=25]",
                "changes to the network's architecture [++model.n_main_block=8]",
            ],
        ),
        (["inference.model_runner=default"], ["this value [inference.model_runner=default]"]),
        (
            ["inference.empty_cache_per_design=true", "logging.inputs=1", "hydra.run.dir=/x"],
            [
                "emptying the CUDA cache per design [inference.empty_cache_per_design=true]",
                "logging the model's inputs [logging.inputs=1]",
                "Hydra's run settings [hydra.run.dir=/x]",
            ],
        ),
        (["paper"], ["argument ['paper'] (expected KEY=VALUE or a Hydra flag)"]),
    )
    for extra, reasons in cases:
        for mode in ("exact", "fast", None):
            stack.reset_for_tests()
            capsys.readouterr()
            m = mode or "fast"
            assert design.refusals(mode, ov + extra) == reasons and design.refusals("off", ov + extra) == [], (
                extra,
                design.refusals(mode, ov + extra),
            )
            rc, man = design.run(mode, ov + extra, tag="t", dry_run=True, python="python")
            err = capsys.readouterr().err
            line = f"[rfdiffusion1-opt] NOT ACTIVE: {m} mode does not support {'; '.join(reasons)}{UNSERVED_TAIL}"
            assert rc == 3 and man == {
                "status": "refused",
                "reason": line.split("NOT ACTIVE: ", 1)[1],
                "mode": m,
                "refused": reasons,
            }, (extra, mode, man)
            assert err.splitlines() == [line] and "DECLINED" not in err, (extra, mode, err)
        stack.reset_for_tests()
        capsys.readouterr()
        rc, man = serve.run("exact", ov + extra, k=2, dry_run=True, python="python")
        assert (
            rc == 3
            and man["refused"] == reasons
            and "serve" not in man
            and capsys.readouterr().err.count("NOT ACTIVE") == 1
        ), extra
        stack.reset_for_tests()
        capsys.readouterr()
        res = warm.run("exact", str(tmp_path / "w"), extra)
        assert (res["status"], res["rc"], res["refused"], res["first_designs"]) == (
            "refused",
            3,
            reasons,
            None,
        ) and capsys.readouterr().err.count("NOT ACTIVE") == 1, extra
        stack.reset_for_tests()
        capsys.readouterr()
        rc, man = design.run("off", ov + extra, dry_run=True, python="python")
        i = man["stock_cmds"][0].index("--")
        assert (
            rc == 0
            and man["mode"] == "off"
            and man["stock_cmds"][0][i + 1 : i + 1 + len(ov + extra)] == ov + extra
            and "NOT ACTIVE" not in capsys.readouterr().err
        ), extra
    stack.reset_for_tests()
    capsys.readouterr()
    p = os.path.join(stack.kit_dir(KIT_BASE), "tests", "cases_public.json")
    rc, man = run_cases(p, str(tmp_path / "o"), "fast", ["inference.symmetry=C3"], dry_run=True, python="python")
    assert (
        rc == 3
        and man["status"] == "refused"
        and capsys.readouterr().err.count("NOT ACTIVE: fast mode does not support symmetric oligomers") == 1
    )
    assert (
        not hasattr(design, "declined")
        and not hasattr(design, "DECLINED_FMT")
        and not hasattr(upstream_args, "DRIVER_KEYS")
        and not hasattr(upstream_args, "eligible")
    )


def test_refused_switches_are_read_as_upstream_reads_them_and_fail_closed(monkeypatch, tmp_path, capsys):
    """Check that rejected overrides are parsed the way upstream parses them."""
    good_box(monkeypatch)
    ov = _hydra(tmp_path, tmp_path / "run" / "binder")
    sw = upstream_args.switched_on
    for v in ("2", "T", "Y", "yes", "on", "1", "true", "True", "TRUE", "none", "~", "01"):
        assert sw("inference.cyclic", v) and sw("scaffoldguided.scaffoldguided", v), v
        for key, feature in (
            ("inference.cyclic", "cyclic peptides"),
            ("scaffoldguided.scaffoldguided", "fold-conditioned design"),
            ("logging.inputs", "logging the model's inputs"),
            ("inference.empty_cache_per_design", "emptying the CUDA cache per design"),
        ):
            why = design.refusals("exact", ov + [f"{key}={v}"])
            assert len(why) == 1 and why[0] == f"{feature} [{key}={v}]", (key, v, why)
    for v in ("false", "False", "FALSE", "0", "null", "NULL", "", " false "):
        assert not sw("inference.cyclic", v), repr(v)
        assert (
            design.refusals(
                "exact", ov + [f"inference.cyclic={v}", f"++scaffoldguided.scaffoldguided={v}", f"logging.inputs={v}"]
            )
            == []
        ), repr(v)
    for v in ("null", "NULL", "Null"):
        assert (
            design.refusals(
                "fast",
                ov
                + [
                    f"inference.symmetry={v}",
                    f"contigmap.inpaint_seq={v}",
                    f"contigmap.provide_seq={v}",
                    f"contigmap.inpaint_str={v}",
                ],
            )
            == []
        ), v
    # Upstream tests these keys with `is not None`, so any value but null enables them.
    for v in ("none", "None", "", "~", "false", "0", "C3"):
        why = design.refusals("fast", ov + [f"inference.symmetry={v}", f"contigmap.inpaint_seq={v}"])
        assert [w.split(" [", 1)[0] for w in why] == ["symmetric oligomers", "sequence inpainting"], (v, why)
    assert design.refusals("exact", ov + ["~inference.cyclic", "~inference.symmetry=C3"]) == []
    stack.reset_for_tests()
    capsys.readouterr()
    rc, man = design.run("exact", ov + ["inference.cyclic=2"], dry_run=True, python="python")
    assert rc == 3 and man["refused"] == ["cyclic peptides [inference.cyclic=2]"]
    assert (
        capsys.readouterr().err.count("NOT ACTIVE: exact mode does not support cyclic peptides [inference.cyclic=2]")
        == 1
    )
    assert design.refusals("exact", ov + ["-cn", "base", "--config-name", "symmetry"]) == [
        "the config file symmetry.yaml [--config-name symmetry]"
    ]
    assert design.refusals("exact", ov + ["--config-name=symmetry", "-cn", "base"]) == [
        "the config file symmetry.yaml [--config-name=symmetry]"
    ]
    assert design.refusals("exact", ov + ["--config-name"]) == ["Hydra flag [--config-name] without a value"]
    assert design.refusals("exact", ov + ["-cn=base"]) == [] and design.refusals("off", ov + ["--config-name"]) == []
    stack.reset_for_tests()
    capsys.readouterr()
    res = warm.run("fast", str(tmp_path / "never"), ["inference.cyclic=T"])
    assert (
        res["rc"] == 3
        and res["status"] == "refused"
        and not (tmp_path / "never").exists()
        and capsys.readouterr().err.count("NOT ACTIVE") == 1
    )


def test_served_overrides_ride_on_the_driver_line(monkeypatch, tmp_path, capsys):
    """Check that supported overrides are passed through to the driver."""
    good_box(monkeypatch)
    ov = _hydra(tmp_path, tmp_path / "run" / "binder")
    served = [
        "potentials.guiding_potentials=[\"type:binder_ROG,weight:2\"]",
        "potentials.guide_scale=2",
        "potentials.guide_decay=quadratic",
        "denoiser.noise_scale_ca=0.5",
        "denoiser.final_noise_scale_ca=1",
        "denoiser.ca_noise_schedule_type=linear",
        "diffuser.partial_T=10",
        "contigmap.length=70-90",
        "inference.align_motif=False",
        "inference.final_step=5",
        "+inference.extra=1",
        "~ppi.hotspot_res",
        "inference.symmetry=null",
        "inference.cyclic=False",
        "inference.model_runner=SelfConditioning",
        "++inference.write_trajectory=False",
        "potentials.olig_intra_all=True",
    ]
    for mode in ("exact", "fast"):
        stack.reset_for_tests()
        capsys.readouterr()
        assert design.refusals(mode, ov + served + ["--config-name", "base"]) == []
        rc, man = design.run(mode, ov + served + ["--config-name", "base"], dry_run=True, python="python")
        err = capsys.readouterr().err
        assert (
            rc == 0
            and man["mode"] == mode
            and man["attach"] == "driver"
            and "NOT ACTIVE" not in err
            and "DECLINED" not in err
        ), (mode, err)
        cmd = man["driver_cmd"]
        composed = [cmd[i + 1] for i, t in enumerate(cmd) if t == "--compose"]
        assert composed == [t for t in served if not t.startswith("++inference.write_trajectory")], (mode, composed)
        assert (
            cmd[3:5] == ["--fixed", "inference.write_trajectory=False"]
            and "--no-traj 1" in " ".join(cmd)
            and "--config-name" not in " ".join(cmd)
        )
    stack.reset_for_tests()
    capsys.readouterr()
    rc, man = design.run(
        "exact",
        ov + ["inference.final_step=5", "denoiser.noise_scale_ca=0.5", "inference.write_trajectory=False"],
        dry_run=True,
        python="python",
    )
    assert rc == 0 and man["mode"] == "exact" and "declined" not in man
    assert man["driver_cmd"][man["driver_cmd"].index("--compose") : man["driver_cmd"].index("--compose") + 4] == [
        "--compose",
        "inference.final_step=5",
        "--compose",
        "denoiser.noise_scale_ca=0.5",
    ]
    assert man["driver_cmd"][3:5] == ["--fixed", "inference.write_trajectory=False"] and "--no-traj 1" in " ".join(
        man["driver_cmd"]
    )


def test_fold_conditioned_design_names_its_target_by_scaffoldguided_on_the_stock_route(monkeypatch, tmp_path, capsys):
    good_box(monkeypatch)
    ov = [
        "scaffoldguided.scaffoldguided=True",
        "scaffoldguided.target_pdb=True",
        "scaffoldguided.target_path=/t/insulin.pdb",
        "scaffoldguided.scaffold_dir=/s",
        "ppi.hotspot_res=[A59,A83,A91]",
        f"inference.output_prefix={tmp_path / 'fc' / 'des'}",
        "inference.num_designs=2",
    ]
    rc, man = design.run("off", ov, dry_run=True, python="python")
    i = man["stock_cmds"][0].index("--")
    assert (
        rc == 0
        and man["mode"] == "off"
        and man["stock_cmds"][0][i + 1 : i + 1 + len(ov)] == ov
        and man["cases"][0]["name"] == "des"
    )
    stack.reset_for_tests()
    capsys.readouterr()
    rc, man = design.run("exact", ov, dry_run=True, python="python")
    assert (
        rc == 3
        and man["status"] == "refused"
        and "does not support fold-conditioned design [scaffoldguided.scaffoldguided=True]" in capsys.readouterr().err
    )
    rc, man = design.run("off", ov[4:], dry_run=True, python="python")
    assert rc == 2 and man["status"] == "usage" and "no target" in man["reason"]


def test_refusals_before_anything_runs(monkeypatch, tmp_path):
    good_box(monkeypatch)
    p = os.path.join(stack.kit_dir(KIT_BASE), "tests", "cases_public.json")
    rc, man = run_cases(p, str(tmp_path / "o"), "turbo")
    assert rc == 3 and man["status"] == "refused" and man["reason"] == "unknown mode 'turbo' (expected off|exact|fast)"
    stray = tmp_path / "stray.json"
    stray.write_text(json.dumps([dict(json.load(open(p))[0], extra=["diffuser.T=25"])]))
    with pytest.raises(design.DesignError, match="'extra' is not supported"):
        run_cases(str(stray), str(tmp_path / "o"), "exact")
    assert not (tmp_path / "o").exists()
    # Existing output directories are allowed, since upstream writes into them.
    (tmp_path / "o" / "pub_ins_195").mkdir(parents=True)
    rc, man = run_cases(p, str(tmp_path / "o"), "exact", dry_run=True, python="python")
    assert rc == 0 and man["status"] == "dry-run"


def test_stubbed_driver_pass_writes_manifest(monkeypatch, tmp_path, capsys):
    good_box(monkeypatch, weights=str(tmp_path / "no_weights"))
    fake = tmp_path / "fake_driver.py"
    fake.write_text(fake_driver_source())
    monkeypatch.setenv("STUBS", os.path.dirname(__file__))
    monkeypatch.setattr(
        stack,
        "driver_command",
        lambda res, cases, out, tag, rfd=None, weights=None, python=None, compose_log=None, compose=None: [
            sys.executable, str(fake), "--cases", cases, "--out", out, "--tag", tag,
            "--no-traj", res.settings.driver_flags[1],
        ],
    )
    p = os.path.join(stack.kit_dir(KIT_BASE), "tests", "cases_public.json")
    rc, man = run_cases(p, str(tmp_path / "out"), "exact", tag="t", num_designs=2)
    assert rc == 0 and man["status"] == "ok", man.get("driver_passes")
    assert (
        man["levers_evidenced"] == ["C1", "E_einsum", "IO1", "P", "W1"]
        and man["levers_missing"] == []
        and man["forbidden_lines"] == 0
    )
    dp = man["driver_passes"][0]
    assert (
        dp["numerics"]["source"] == "torch"
        and dp["numerics"]["mismatch"] == []
        and dp["numerics"]["policy"] == "fp32_strict"
    )
    assert not ({"ready_s", "wall_s", "first_design"} & set(dp))
    assert (
        dp["cmd"][dp["cmd"].index("--cases") + 1].startswith(tempfile.gettempdir())
        and not (tmp_path / "out" / "cases.json").exists()
        and not (tmp_path / "out" / "_cases").exists()
    )
    err = capsys.readouterr().err
    i_plan, i_ev, i_active = (
        err.index("[rfdiffusion1-opt] PLAN mode=exact "),
        err.index("[rfdiffusion1-opt] EVIDENCE "),
        err.index("[rfdiffusion1-opt] ACTIVE mode=exact "),
    )
    assert i_plan < i_ev < i_active and err.count("[rfdiffusion1-opt] ACTIVE ") == 1
    assert man["activation"]["proven"] is True and man["activation"]["proven_by"].startswith("the log shows ")
    assert "[rfdiffusion1-opt] ready " not in err
    rep = stack.status()
    assert (
        rep["levers_applied"] == ["C1", "E_einsum", "IO1", "P", "W1"]
        and rep["levers_unavailable"] == []
        and rep["partial"] is False
    )
    assert man["outputs"]["n_pdb"] == 2 * len(man["cases"]) and man["outputs"]["n_traj"] == 4 * len(man["cases"])
    m = json.load(open(tmp_path / "out" / "opt_manifest.json"))
    assert (
        m["schema"] == "rfdiffusion1_opt.manifest/2" == SCHEMA
        and m["mode"] == "exact"
        and m["line"].startswith("RFD_PDBIO=1 <fast_inference>/drivers/rfd_bench.py")
    )
    assert m["det"] == 0 and not {"recipe", "recipe_line", "host", "declined"} & set(m)
    assert (
        m["weights"] == {"dir": str(tmp_path / "no_weights"), "files": {}} and m["activation"]["gpu"]["class"] == "H100"
    )
    assert all("sha256" not in json.dumps(m[k]) for k in ("weights", "outputs")) and "pinned" not in json.dumps(
        m["weights"]
    )
    assert m["outputs"]["expected"] == 2 * len(man["cases"]) and set(m["outputs"]["cases"]) == {
        c["name"] for c in man["cases"]
    }
    per = m["outputs"]["cases"]["pub_ins_195"]
    assert (
        per["prefix"] == str(tmp_path / "out" / "pub_ins_195" / "des")
        and per["indices"] == [0, 1]
        and per["designs"]["0"] == {"pdb": True, "trb": True, "traj": ["des_0_Xt-1_traj.pdb", "des_0_pX0_traj.pdb"]}
    )
    assert os.path.isfile(tmp_path / "out" / "t.log") and os.path.isfile(tmp_path / "out" / "t_timings.json")
    assert (
        m["activation"] == {k: v for k, v in man["activation"].items()}
        and "pins" not in m["activation"]
        and "forced" not in m["activation"]
    )
    rc, man2 = run_cases(
        p,
        str(tmp_path / "out_nt"),
        "exact",
        ["inference.write_trajectory=False", "inference.cautious=False"],
        tag="t",
        num_designs=1,
    )
    assert (
        rc == 0
        and len(man2["driver_passes"]) == 1
        and man2["outputs"]["n_traj"] == 0
        and man2["outputs"]["n_pdb"] == len(man2["cases"])
    )
    assert man2["overrides"] == ["inference.write_trajectory=False", "inference.cautious=False"] and man2[
        "compose_overrides"
    ][:2] == ["inference.write_trajectory=False", "inference.cautious=False"]


def test_hydra_form_pass_writes_where_upstream_writes(monkeypatch, tmp_path, capsys):
    """Check that a run given Hydra overrides writes outputs where upstream would."""
    good_box(monkeypatch)
    fake = tmp_path / "fake_driver.py"
    fake.write_text(fake_driver_source())
    monkeypatch.setenv("STUBS", os.path.dirname(__file__))
    monkeypatch.setattr(
        stack,
        "driver_command",
        lambda res, cases, out, tag, rfd=None, weights=None, python=None, compose_log=None, compose=None: [
            sys.executable, str(fake), "--cases", cases, "--out", out, "--tag", tag,
            "--no-traj", res.settings.driver_flags[1],
        ],
    )
    run = tmp_path / "run"
    ov = _hydra(tmp_path, run / "binder")
    rc, man = design.run("exact", ov, tag="t")
    err = capsys.readouterr().err
    assert rc == 0 and man["status"] == "ok" and man["out_dir"] == str(run), (man.get("status"), err[-600:])
    assert sorted(f for f in os.listdir(run) if not f.startswith("traj")) == [
        "binder_3.pdb",
        "binder_3.trb",
        "binder_4.pdb",
        "binder_4.trb",
        "opt_manifest.json",
        "t.log",
        "t_timings.json",
    ]
    assert sorted(os.listdir(run / "traj")) == [
        "binder_3_Xt-1_traj.pdb",
        "binder_3_pX0_traj.pdb",
        "binder_4_Xt-1_traj.pdb",
        "binder_4_pX0_traj.pdb",
    ]
    assert (
        man["outputs"]["n_pdb"] == 2
        and man["outputs"]["cases"]["binder"]["prefix"] == str(run / "binder")
        and man["outputs"]["cases"]["binder"]["indices"] == [3, 4]
    )
    dp = man["driver_passes"][0]
    assert "first_design" not in dp and "[rfdiffusion1-opt] ready " not in err
    assert "[rfdiffusion1-opt] RUN mode=exact cases=1 designs=2 process=resident " in err and man["cases"][0][
        "prefix"
    ] == str(run / "binder")
    m = json.load(open(run / "opt_manifest.json"))
    assert m["overrides"] == ov and m["cases"][0]["startnum"] == 3 and m["status"] == "ok"
    stack.reset_for_tests()
    report.reset_for_tests()
    capsys.readouterr()
    ov2 = _hydra(tmp_path, tmp_path / "run2" / "sub" / "d")
    rc, man2 = design.run("exact", ov2, tag="t")
    assert rc == 0 and man2["status"] == "ok" and man2["out_dir"] == str(tmp_path / "run2" / "sub")
    assert sorted(f for f in os.listdir(tmp_path / "run2" / "sub") if f != "traj") == [
        "d_3.pdb",
        "d_3.trb",
        "d_4.pdb",
        "d_4.trb",
        "opt_manifest.json",
        "t.log",
        "t_timings.json",
    ]
    stack.reset_for_tests()
    report.reset_for_tests()
    capsys.readouterr()
    monkeypatch.setenv("N_OUT", "1")
    rc, man3 = design.run("exact", _hydra(tmp_path, tmp_path / "run3" / "d"), tag="t")
    assert (
        rc == 1
        and man3["status"] == "incomplete"
        and man3["incomplete"] == "1/2"
        and man3["outputs_note"] == "expected 2 designs, found 1"
    )


def test_stubbed_driver_missing_evidence_is_partial(monkeypatch, tmp_path, capsys):
    """Check that a run missing an optimization's log line is reported as partial."""
    good_box(monkeypatch)
    fake = tmp_path / "fake_driver.py"
    fake.write_text(fake_driver_source(evidence="print('Optimization C1 (cached constants) enabled: []')", final=""))
    monkeypatch.setenv("STUBS", os.path.dirname(__file__))
    monkeypatch.setattr(
        stack,
        "driver_command",
        lambda res, cases, out, tag, rfd=None, weights=None, python=None, compose_log=None, compose=None: [
            sys.executable, str(fake), "--cases", cases, "--out", out, "--tag", tag,
        ],
    )
    p = os.path.join(stack.kit_dir(KIT_BASE), "tests", "cases_public.json")
    rc, man = run_cases(p, str(tmp_path / "out"), "exact", num_designs=1, tag="t")
    assert (
        rc == report.EXIT_NOT_ACTIVE == 3
        and man["status"] == "partial"
        and set(man["levers_missing"]) == {"P", "E_einsum", "W1", "IO1"}
        and "allow_partial" not in man
    )
    assert man["partial"] == ["P", "E_einsum", "W1", "IO1"] and man["exit_code"] == 3 and man["incomplete"] is None
    assert man["partial_reason"] == "the log does not show P, E_einsum, W1, IO1"
    err = capsys.readouterr().err
    line = (
        "[rfdiffusion1-opt] NOT ACTIVE: some optimizations did not run as expected (the log does not show P, "
        "E_einsum, W1, IO1). The designs were kept, but check opt_manifest.json before using them."
    )
    assert line in err.splitlines() and report.NOT_ACTIVE_PARTIAL_RE.search(err)
    assert json.load(open(tmp_path / "out" / "opt_manifest.json"))["partial"] == ["P", "E_einsum", "W1", "IO1"]
    rep = stack.status()
    assert (
        rep["partial"] is True
        and rep["levers_unavailable"] == ["E_einsum", "IO1", "P", "W1"]
        and rep["levers_applied"] == ["C1"]
    )
    import inspect

    assert "allow_partial" not in inspect.signature(design.run).parameters
    monkeypatch.setenv("N_OUT", "0")
    rc4, man4 = run_cases(p, str(tmp_path / "out4"), "exact", num_designs=1, tag="t")
    assert (
        rc4 == 1
        and man4["status"] == "incomplete"
        and man4["partial"] == ["P", "E_einsum", "W1", "IO1"]
        and man4["incomplete"] == f"0/{len(man4['cases'])}"
    )
    err = capsys.readouterr().err
    assert (
        "[rfdiffusion1-opt] PARTIAL: some optimizations did not run as expected" in err
        and "Run status: incomplete (only 0/" in err
        and "NOT ACTIVE" not in err
    )


def test_warm_carries_the_design_pass_exit_code(monkeypatch, tmp_path, capsys):
    """Check that `warm` returns the status and exit code of its design run."""
    from rfdiffusion1_opt import warm, cli

    good_box(monkeypatch)
    fake = tmp_path / "fake_driver.py"
    fake.write_text(fake_driver_source(evidence="print('Optimization C1 (cached constants) enabled: []')", final=""))
    monkeypatch.setenv("STUBS", os.path.dirname(__file__))
    monkeypatch.setattr(
        stack,
        "driver_command",
        lambda res, cases, out, tag, rfd=None, weights=None, python=None, compose_log=None, compose=None: [
            sys.executable, str(fake), "--cases", cases, "--out", out, "--tag", tag,
        ],
    )
    res = warm.run("exact", str(tmp_path / "w"))
    assert (
        res["status"] == "partial"
        and res["rc"] == 3
        and res["first_designs"]["status"] == "partial"
        and "allow_partial" not in res
    )
    assert res["first_designs"]["n_pdb"] == len(
        json.load(open(os.path.join(stack.kit_dir(KIT_BASE), "tests", "cases_public.json")))
    )
    assert report.NOT_ACTIVE_PARTIAL_RE.search(capsys.readouterr().err)
    a = cli.build_parser().parse_args(["warm", "--mode", "exact", "--out_dir", str(tmp_path / "w2")])
    assert cli.cmd_warm(a) == 3 and report.NOT_ACTIVE_PARTIAL_RE.search(capsys.readouterr().err)
    with pytest.raises(SystemExit) as ex:
        cli.build_parser().parse_args(["warm", "--mode", "exact", "--out_dir", str(tmp_path / "w3"), "--allow-partial"])
    assert ex.value.code == 2 and not (tmp_path / "w3").exists()
    stack.reset_for_tests()
    report.reset_for_tests()
    capsys.readouterr()
    res = warm.run("exact", str(tmp_path / "w4"))
    assert (
        res["status"] == "partial"
        and "[rfdiffusion1-opt] WARM partial mode=exact "
        f"first_designs={res['first_designs']['n_pdb']} out={tmp_path / 'w4'}"
        in capsys.readouterr().err
    )


def test_driver_death_before_any_lever_is_not_active(monkeypatch, tmp_path, capsys):
    """Check that the run exits 3 if the driver dies before any optimization applies."""
    good_box(monkeypatch)
    fake = tmp_path / "dies_at_import.py"
    fake.write_text(
        "import sys\n"
        "sys.stderr.write('Traceback (most recent call last)\\nModuleNotFoundError: no module "
        "named dgl\\n'); sys.exit(1)\n"
    )
    monkeypatch.setattr(
        stack,
        "driver_command",
        lambda res, cases, out, tag, rfd=None, weights=None, python=None, compose_log=None, compose=None: [
            sys.executable, str(fake), "--cases", cases, "--out", out, "--tag", tag,
        ],
    )
    p = os.path.join(stack.kit_dir(KIT_BASE), "tests", "cases_public.json")
    rc, man = run_cases(p, str(tmp_path / "out"), "exact", num_designs=1, tag="t")
    assert rc == report.EXIT_NOT_ACTIVE == 3 and man["status"] == "failed" and man["exit_code"] == 3, man
    assert man["reason"].startswith("the run exited with code 1 before any optimization was applied. See ")
    err = capsys.readouterr().err
    assert "[rfdiffusion1-opt] NOT ACTIVE: the run exited with code 1 before any optimization was applied" in err
    assert "[rfdiffusion1-opt] PLAN mode=exact " in err and "[rfdiffusion1-opt] ACTIVE " not in err
    late = tmp_path / "dies_late.py"
    late.write_text(
        "import sys\n"
        "print('Optimization C1 (cached constants) enabled: []'); print('Optimization P (faster preprocessing) "
        "enabled: True'); print('Optimization E_einsum (faster einsum) enabled: {}'); sys.exit(7)\n"
    )
    monkeypatch.setattr(
        stack,
        "driver_command",
        lambda res, cases, out, tag, rfd=None, weights=None, python=None, compose_log=None, compose=None: [
            sys.executable, str(late), "--cases", cases, "--out", out, "--tag", tag,
        ],
    )
    rc2, man2 = run_cases(p, str(tmp_path / "out2"), "exact", num_designs=1, tag="t")
    assert (
        rc2 == report.EXIT_FAIL == 1 and man2["status"] == "failed" and man2["reason"] == "the run exited with code 7"
    )


def test_weights_are_recorded_never_refused(monkeypatch, tmp_path, capsys):
    """Check that checkpoint files are recorded, not hashed or rejected."""
    from rfdiffusion1_opt import manifest

    zoo = tmp_path / "zoo"
    zoo.mkdir()
    (zoo / "Complex_base_ckpt.pt").write_bytes(b"x")
    (zoo / "mine.pt").write_bytes(b"y")
    rec = manifest.checkpoint_record(
        str(zoo),
        [
            {"name": "a", "ckpt": "mine.pt"},
            {"name": "b", "ckpt": "gone.pt"},
            {"name": "c"},
            {"name": "d", "ckpt_path": str(zoo / "mine.pt")},
        ],
    )
    assert rec == {
        "dir": str(zoo),
        "files": {
            "gone.pt": {"present": False},
            "mine.pt": {"present": True},
            str(zoo / "mine.pt"): {"present": True, "override_path": True},
        },
    }
    assert manifest.checkpoint_record(None, [{"name": "c"}]) == {"dir": None, "files": {}}
    for gone in ("announce_weights", "pinned_weights"):
        assert not hasattr(manifest, gone), gone
    assert not hasattr(report, "weights_line")
    good_box(monkeypatch, weights=str(zoo))
    p = os.path.join(stack.kit_dir(KIT_BASE), "tests", "cases_public.json")
    rc, man = run_cases(p, str(tmp_path / "o"), "exact", dry_run=True, python="python")
    assert rc == 0 and man["status"] == "dry-run" and man["weights"] == {"dir": str(zoo), "files": {}}
    err = capsys.readouterr().err
    assert (
        "weights" not in err.replace("--weights", "")
        and "NOT ACTIVE" not in err
        and not man["activation"].get("would_refuse")
    )
    typed = _hydra(
        tmp_path,
        tmp_path / "r" / "d",
        f"inference.ckpt_override_path={zoo / 'mine.pt'}",
        f"inference.model_directory_path={zoo}",
    )
    rc, man_h = design.run("exact", typed, dry_run=True, python="python")
    assert (
        rc == 0
        and man_h["weights"]["files"][str(zoo / "mine.pt")] == {"present": True, "override_path": True}
        and man_h["weights"]["dir"] == str(zoo)
    )
    assert f"inference.ckpt_override_path={zoo / 'mine.pt'}" in man_h["driver_cmd"] and man_h["activation"][
        "weights"
    ] == str(zoo)


def test_counter_defects_gate_the_kits_final_counters(tmp_path):
    """Check the final-counter rules for W1 and K2."""
    p = tmp_path / "t.json"
    ok = {
        "fullgraph_final": {"n_capture": 2, "capture_errors": [], "eager_fallback_calls": 0},
        "triton_ln_final": {"n_triton": 812, "n_fallback": 40, "reason": ""},
    }
    p.write_text(json.dumps(ok))
    # Small LayerNorms fall back to torch by design, so `n_fallback > 0` is not a defect.
    assert design.counter_defects(str(p), ["C1", "P", "E_einsum", "W1", "T2", "K2", "TF32"]) == []
    bad = json.loads(json.dumps(ok))
    bad["fullgraph_final"].update(eager_fallback_calls=40, capture_errors=["fullgraph: RuntimeError: x"])
    p.write_text(json.dumps(bad))
    d = design.counter_defects(str(p), ["W1", "K2"])
    assert d == [
        "W1: the model ran without CUDA graphs after a failed capture (fullgraph_final.eager_fallback_calls=40)",
        "W1: a CUDA graph could not be captured (fullgraph_final.capture_errors=['fullgraph: RuntimeError: x'])",
    ]
    bad = json.loads(json.dumps(ok))
    bad["triton_ln_final"].update(n_triton=0, reason="import failed")
    del bad["fullgraph_final"]["n_capture"]
    p.write_text(json.dumps(bad))
    d = design.counter_defects(str(p), ["W1", "K2"])
    assert d == [
        "W1: the run did not record fullgraph_final.n_capture",
        "K2: the Triton LayerNorm was never used (triton_ln_final.n_triton=0)",
        "K2: the Triton LayerNorm reported a problem (triton_ln_final.reason='import failed')",
    ]
    assert design.counter_defects(str(tmp_path / "absent.json"), ["W1"])[0].startswith("W1: could not read ")
    assert design.counter_defects(str(tmp_path / "absent.json"), ["C1", "P"]) == [] and set(design.COUNTER_RULES) == {
        "W1",
        "K2",
    }


def test_numerics_declaration_follows_the_levers_and_the_torch_readback_is_gated():
    """Check that a TF32 mismatch between the driver and the mode is reported."""
    from rfdiffusion1_opt.tests._stubs import PRECISION_FP32, PRECISION_TF32

    fast, exact = modes.resolve("fast"), modes.resolve("exact")
    assert (
        modes.numerics("fast", levers=fast.levers)["policy"] == "tf32"
        and modes.numerics("fast", levers=modes.resolve("exact").levers)["policy"] == "fp32_strict"
    )
    n = modes.numerics("fast", dict(PRECISION_TF32), levers=fast.levers)
    assert n["source"] == "torch" and n["mismatch"] == [] and design.numerics_defects(n) == []
    n = modes.numerics("fast", dict(PRECISION_FP32), levers=fast.levers)
    assert n["mismatch"] == ["matmul_tf32", "cudnn_tf32"] and design.numerics_defects(n) == [
        "the precision setting matmul_tf32 was False, but should be True",
        "the precision setting cudnn_tf32 was False, but should be True",
    ]
    n = modes.numerics("exact", dict(PRECISION_TF32), levers=exact.levers)
    assert n["mismatch"] == ["matmul_tf32", "cudnn_tf32"] and design.numerics_defects(n) == [
        "the precision setting matmul_tf32 was True, but should be False",
        "the precision setting cudnn_tf32 was True, but should be False",
    ]
    assert design.numerics_defects(modes.numerics("exact", dict(PRECISION_FP32), levers=exact.levers)) == []
    part = {k: v for k, v in PRECISION_FP32.items() if k != "cudnn_tf32"}
    n = modes.numerics("exact", part, levers=exact.levers)
    assert (
        n["source"] == "torch"
        and n["missing"] == ["cudnn_tf32"]
        and design.numerics_defects(n) == ["could not check the precision, because the run did not record cudnn_tf32"]
    )
    assert design.numerics_defects(modes.numerics("fast", {"param_dtype": "torch.float32"}, levers=fast.levers)) == [
        "could not check the precision, because the run did not record matmul_tf32",
        "could not check the precision, because the run did not record cudnn_tf32",
    ]
    assert design.numerics_defects(None) == ["could not check the precision, because the run did not record it"]
    assert (
        design.numerics_defects(modes.numerics("off")) == [] and design.numerics_defects(modes.numerics("exact")) == []
    )


def test_io1_counters_gate_and_the_io_census_line(tmp_path, monkeypatch, capsys):
    """Check the IO1 PDB writer's final counters and log line."""
    log = tmp_path / "d.log"
    log.write_text(
        "x\n[rfdiffusion1-opt.driver_run] PDBIO_FINAL "
        + json.dumps(dict(armed=True, n_calls=9, n_verified=2, n_mismatch=0, mismatches=[], seconds=0.4))
        + "\n"
    )
    c = design.io_counters(str(log))
    assert (
        c["n_verified"] == 2
        and design.io_defects(c, ["C1", "IO1"]) == []
        and design.io_defects(None, ["C1"]) == []
        and design.io_defects(c, ["C1"]) == []
    )
    assert design.io_defects(None, ["IO1"]) == ["IO1: the run ended before the PDB writer reported its checks"]
    bad = dict(c, n_mismatch=1, mismatches=["writepdb((8, 4, 3):torch.float32,...)"], n_verified=0)
    assert design.io_defects(bad, ["IO1"]) == [
        "IO1: the faster PDB writer differed from the original 1 time(s): ['writepdb((8, 4, 3):torch.float32,...)']",
        "IO1: the faster PDB writer was never compared with the original",
    ]
    assert (
        report.io_line("t", c) == "[rfdiffusion1-opt] IO pass=t io=numpy confirmed=2 mismatches=0 calls=9 seconds=0.40"
        and report.io_line("t", None) == "[rfdiffusion1-opt] IO pass=t io=unreadable"
    )
    good_box(monkeypatch)
    fake = tmp_path / "fake_driver.py"
    fake.write_text(fake_driver_source())
    monkeypatch.setenv("STUBS", os.path.dirname(__file__))
    monkeypatch.setattr(
        stack,
        "driver_command",
        lambda res, cases, out, tag, rfd=None, weights=None, python=None, compose_log=None, compose=None: [
            sys.executable, str(fake), "--cases", cases, "--out", out, "--tag", tag,
            "--no-traj", res.settings.driver_flags[1],
        ],
    )
    p = os.path.join(stack.kit_dir(KIT_BASE), "tests", "cases_public.json")
    rc, man = run_cases(p, str(tmp_path / "out"), "exact", tag="t", num_designs=1)
    err = capsys.readouterr().err
    assert rc == 0 and man["status"] == "ok" and man["driver_passes"][0]["io"]["n_verified"] == 2, (
        man.get("status"),
        err[-600:],
    )
    assert "[rfdiffusion1-opt] IO pass=t io=numpy confirmed=2 mismatches=0 calls=3 seconds=0.10" in err.splitlines()
    stack.reset_for_tests()
    report.reset_for_tests()
    good_box(monkeypatch)
    fake.write_text(
        fake_driver_source()
        .replace("n_mismatch=0", "n_mismatch=1")
        .replace("mismatches=[]", "mismatches=['writepdb(...)']")
    )
    rc, man = run_cases(p, str(tmp_path / "out2"), "exact", tag="t", num_designs=1)
    err = capsys.readouterr().err
    assert rc == report.EXIT_NOT_ACTIVE == 3 and man["status"] == "partial" and man["forbidden_lines"] == 1, (
        man.get("status"),
        err[-600:],
    )
    assert man["driver_passes"][0]["evidence"]["forbidden"] == [
        "IO1: the faster PDB writer differed from the original 1 time(s): ['writepdb(...)']"
    ]
    assert "[rfdiffusion1-opt] IO pass=t io=numpy confirmed=2 mismatches=1 calls=3 seconds=0.10" in err.splitlines()
    stack.reset_for_tests()
    report.reset_for_tests()


def test_is_oom_is_the_one_classifier():
    assert design.is_oom is is_oom
    # Mimics torch.cuda.OutOfMemoryError without importing torch.
    standin = type("OutOfMemoryError", (RuntimeError,), {})
    assert is_oom(standin("CUDA out of memory (mock)")) and is_oom(standin("")) and is_oom(MemoryError())
    assert (
        is_oom(RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"))
        and is_oom(RuntimeError("x")) is False
        and is_oom(ValueError("capture failed")) is False
    )
    try:
        import torch  # noqa: F401
    except ImportError:
        torch = None
    if torch is not None:
        assert is_oom(torch.cuda.OutOfMemoryError("CUDA out of memory (mock)"))
    wrapped = RuntimeError("capture failed")
    wrapped.__cause__ = standin("CUDA out of memory (mock)")
    assert is_oom(wrapped)
    src = {f: open(os.path.join(PKG, f), encoding="utf-8").read() for f in os.listdir(PKG) if f.endswith(".py")}
    assert [
        f for f, s in src.items() if re.search(r"out of memory|OutOfMemoryError", s, re.I) and f != "design.py"
    ] == []
    assert "from opt_core.oom import is_oom" in src["design.py"] and not re.search(
        r"def is_oom|cuda out of memory", src["design.py"], re.I
    )


def test_an_oom_line_in_a_driver_log_is_forbidden(tmp_path):
    log = tmp_path / "t.log"
    log.write_text(
        "Optimization C1 (cached constants) enabled: ['chain_breaks']\n"
        "Optimization W1 (CUDA graphs) enabled: True (2 graphs)\n"
        "FGSTATS_FINAL t {\"n_replay\": 1, \"capture_errors\": [\"fullgraph: OutOfMemoryError: CUDA out of memory. "
        "Tried to allocate 1.2 GiB (mock)\"], \"eager_fallback_calls\": 40}\n"
        "FGSTATS_FINAL u {\"capture_errors\": [\"fullgraph: RuntimeError: capture failed (mock)\"]}\n"
    )
    ev = design.read_evidence(str(log), ["W1", "P"])
    assert (
        ev["applied"] == ["W1"]
        and ev["missing"] == ["P"]
        and len(ev["forbidden"]) == 1
        and "CUDA out of memory" in ev["forbidden"][0]
    )


def _raised(message, file="/x/rfd_bench.py"):
    return f'Traceback (most recent call last):\n  File "{file}", line 1, in f\n    f()\n{message}\n'


NO_MEMORY = _raised("torch.OutOfMemoryError: CUDA out of memory.")
NO_COMPILER = _raised("RuntimeError: Failed to find C compiler.", "/x/triton/runtime/build.py")
WROTE_ONE = "[d] Wrote d_5.pdb (60 residues, 50 steps)\n"
OTHER_JOBS = "[e] Wrote e_6.pdb (60 residues, 50 steps)\n[d] Wrote d_7.pdb (60 residues, 50 steps)\n"
LAST_TWO = [["inference.design_startnum=6", "inference.num_designs=2"]]


@pytest.mark.parametrize(
    "log, pack, expected",
    [
        (NO_COMPILER, None, ("exact", [])),
        (WROTE_ONE + NO_COMPILER, None, ("exact", LAST_TWO)),
        (WROTE_ONE + _raised("RuntimeError: CUDA error: misaligned address", "/x/rfd_fullgraph.py"), None, None),
        (_raised("ImportError: torch", "/x/rfd_se3fast/__init__.py").replace("f()", "import torch"), None, None),
        (NO_MEMORY, None, ("off", [])),
        (WROTE_ONE + NO_MEMORY, None, ("off", LAST_TWO)),
        (WROTE_ONE + OTHER_JOBS + NO_MEMORY, None, ("off", LAST_TWO)),
        (NO_MEMORY, {"k": 3}, ("fast", [])),
        (_raised("AssertionError: ('Z', 1) is not in pdb file!"), None, None),
    ],
)
def test_which_failures_are_retried(tmp_path, log, pack, expected):
    from rfdiffusion1_opt import fallback

    path, got = tmp_path / "run.log", None
    path.write_text(log)
    try:
        fallback.check_failure("fast", pack, [str(path)], [], [{"name": "d", "startnum": 5, "num_designs": 3}])
    except fallback.Retry as retry:
        got = retry.mode, retry.rest
    assert got == expected


def _fake_oom_driver(tmp_path, capture_error):
    fake = tmp_path / "fake_driver.py"
    st = {"n_replay": 3, "n_capture": 1, "capture_errors": [capture_error], "eager_fallback_calls": 40}
    fake.write_text(
        fake_driver_source(
            final=f"fullgraph_final={st!r}",
            extra=(
                f"if {capture_error!r} == 'RAISE': raise type('OutOfMemoryError', (RuntimeError,), {{}})('CUDA out of "
                "memory. Tried to allocate 1.20 GiB (mock)')\n"
                f"print('FGSTATS_FINAL', tag, json.dumps({st!r}), flush=True)\n"
            ),
        )
    )
    return fake


@pytest.mark.parametrize(
    "capture_error, rc_expected, forbidden",
    [
        ("fullgraph: OutOfMemoryError: CUDA out of memory. Tried to allocate 1.20 GiB (mock)", 3, 3),
        ("fullgraph: RuntimeError: capture failed (mock)", 0, 2),
        ("RAISE", 1, 0),  # OOM re-raised by the driver fails the pass.
    ],
)
def test_oom_met_by_a_driver_propagates_through_the_design_entry(
    monkeypatch, tmp_path, capsys, capture_error, rc_expected, forbidden
):
    stack.reset_for_tests()
    report.reset_for_tests()
    good_box(monkeypatch, weights=str(tmp_path / "no_weights"))
    fake = _fake_oom_driver(tmp_path, capture_error)
    monkeypatch.setenv("STUBS", os.path.dirname(__file__))
    monkeypatch.setattr(
        stack,
        "driver_command",
        lambda res, cases, out, tag, rfd=None, weights=None, python=None, compose_log=None, compose=None: [
            sys.executable, str(fake), "--cases", cases, "--out", out, "--tag", tag,
            "--no-traj", res.settings.driver_flags[1],
        ],
    )
    p = os.path.join(stack.kit_dir(KIT_BASE), "tests", "cases_public.json")
    rc, man = run_cases(p, str(tmp_path / "out"), "exact", tag="t", num_designs=2)
    err = capsys.readouterr().err
    assert rc == rc_expected, (man.get("status"), err[-600:])
    if rc_expected == 3:
        assert man["status"] == "partial" and man["forbidden_lines"] == forbidden and man["levers_missing"] == []
        assert (
            "[rfdiffusion1-opt] NOT ACTIVE: some optimizations did not run as expected" in err
            and "CUDA graph" in err
            and f"[rfdiffusion1-opt] EVIDENCE levers=C1,P,E_einsum,W1,IO1 missing=none forbidden={forbidden}" in err
        )
    elif rc_expected == 1:
        assert (
            man["status"] == "failed"
            and man["forbidden_lines"] >= 2
            and "NOT ACTIVE" not in err.split("[rfdiffusion1-opt] EVIDENCE")[0]
        )
    else:
        assert man["status"] == "partial" and man["forbidden_lines"] == forbidden and "NOT ACTIVE" not in err
        assert "WARNING: all designs were written" in err and capture_error in err
    stack.reset_for_tests()
    report.reset_for_tests()


def test_the_capture_reroute_re_raises_an_oom_first():
    """Check that the capture fallback re-raises out-of-memory errors first."""
    for rel in CAPTURE_REROUTE_SITES:
        src = open(os.path.join(FORWARD, rel), encoding="utf-8").read().splitlines()
        assert sum(ln.strip() == "from opt_core.oom import is_oom" for ln in src) == 1, rel
        handlers = [
            n
            for n, ln in enumerate(src)
            if ln.strip() == "except Exception as e:" and any("capture_errors" in l2 for l2 in src[n + 1 : n + 4])
        ]
        assert len(handlers) == 1, (rel, handlers)
        body = next(ln.strip() for ln in src[handlers[0] + 1 :] if ln.strip() and not ln.strip().startswith("#"))
        assert body == "if is_oom(e): raise", (rel, body)
