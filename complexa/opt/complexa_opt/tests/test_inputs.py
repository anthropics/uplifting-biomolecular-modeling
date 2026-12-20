"""Tests for loading target entry files and rendering Hydra overrides."""

import json
import os

import pytest

from complexa_opt import inputs


def write(tmp_path, doc, name="e.json"):
    p = tmp_path / name
    p.write_text(json.dumps(doc))
    return str(p)


def entry(tmp_path, **over):
    pdb = tmp_path / "target.pdb"
    pdb.write_text("ATOM\n")
    e = {
        "source": "custom",
        "target_filename": "1st_target",
        "target_path": str(pdb),
        "target_input": "A1-115",
        "hotspot_residues": ["A56", "A115"],
        "binder_length": [80, 80],
        "pdb_id": None,
    }
    e.update(over)
    return e


def test_load_entry_and_overrides(tmp_path):
    e = entry(tmp_path)
    item, got = inputs.load_entry(write(tmp_path, {"1st_target": e}))
    assert item == "1st_target" and got == e
    assert inputs.overrides(item, got) == [
        "++generation.task_name=1st_target",
        "++generation.target_dict_cfg={1st_target:{source:'custom',target_filename:'1st_target',"
        f"target_path:'{e['target_path']}',"
        "target_input:'A1-115',hotspot_residues:['A56','A115'],binder_length:[80,80],pdb_id:null}}",
    ]
    assert inputs.binder_length(got) == 80
    item2, got2 = inputs.load_entry(write(tmp_path, {"target_dict_cfg": {"x_1": dict(e, source="custom")}}, "f.json"))
    assert item2 == "x_1" and inputs.overrides(item2, got2)[1].startswith(
        "++generation.target_dict_cfg={x_1:{source:'custom',target_filename:'1st_target',"
    )


@pytest.mark.parametrize("doc_fn, words", [
    (lambda e: {"a": e, "b": e}, "exactly one top-level key"),
    (lambda e: {}, "exactly one top-level key"),
    (lambda e: [e], "exactly one top-level key"),
    (lambda e: {"a": "notamapping"}, "must be a dictionary"),
    (lambda e: {" ": e}, "target name is empty"),
])
def test_only_the_files_shape_is_refused(tmp_path, doc_fn, words):
    with pytest.raises(inputs.InputError, match=words):
        inputs.load_entry(write(tmp_path, doc_fn(entry(tmp_path))))


@pytest.mark.parametrize("doc_fn", [
    lambda e: {"a": dict(e, steps=400)},
    lambda e: {"a": {k: v for k, v in e.items() if k != "hotspot_residues"}},
    lambda e: {"a": dict(e, target_path="/nonexistent/x.pdb")},
    lambda e: {"a": dict(e, target_input="A1 115", hotspot_residues=["56"], binder_length=[90, 80], pdb_id="1abc A", source="")},
    lambda e: {"1234": e},
    lambda e: {"lig_1": {"ligand": "ATP", "smiles": "C1=CC=CC=C1", "binder_length": [60, 90]}},
])
def test_values_and_key_sets_pass_through(tmp_path, doc_fn):
    item, got = inputs.load_entry(write(tmp_path, doc_fn(entry(tmp_path))))
    toks = inputs.overrides(item, got)
    assert toks[0] == f"++generation.task_name={item}" and toks[1].startswith(
        "++generation.target_dict_cfg={" + item + ":{"
    )
    for k in got:
        assert f"{k}:" in toks[1]


def test_relative_target_path_resolves_against_the_entry_dir(tmp_path):
    case = tmp_path / "inputs" / "2nd_target"
    case.mkdir(parents=True)
    (case / "target.pdb").write_text("ATOM\n")
    e = dict(entry(tmp_path), target_path="2nd_target/target.pdb")
    p = tmp_path / "inputs" / "2nd_target.json"
    p.write_text(json.dumps({"2nd_target": e}))
    item, got = inputs.load_entry(str(p))
    assert got["target_path"] == str(case / "target.pdb") and os.path.isabs(got["target_path"])
    assert f"target_path:'{case / 'target.pdb'}'," in inputs.overrides(item, got)[1]
    here = os.getcwd()
    try:  # Resolution must not depend on the current directory.
        os.chdir(str(tmp_path))
        assert inputs.load_entry(os.path.join("inputs", "2nd_target.json"))[1]["target_path"] == str(
            case / "target.pdb"
        )
    finally:
        os.chdir(here)


def test_missing_file_and_bad_json(tmp_path):
    with pytest.raises(inputs.InputError, match="no such file"):
        inputs.load_entry(str(tmp_path / "nope.json"))
    p = tmp_path / "e.txt"
    p.write_text("{not json")
    with pytest.raises(inputs.InputError, match="not valid JSON"):
        inputs.load_entry(str(p))


def test_render_quotes_and_escapes_instead_of_refusing():
    assert (
        inputs.render(None) == "null"
        and inputs.render(True) == "true"
        and inputs.render(3) == "3"
        and inputs.render([1, "A5"]) == "[1,'A5']"
    )
    assert inputs.render("has space") == "'has space'"
    assert inputs.render("it's") == "'it\\'s'"
    assert inputs.render({"k": [1, None]}) == "{k:[1,null]}"


def test_the_dictionary_token_parses_and_merges_under_hydra(tmp_path):
    """Check that the dict-valued override parses and merges under Hydra.

    Hydra's key grammar rejects path elements that start with a digit, such as `2nd_target`.
    """
    pytest.importorskip("hydra")
    from hydra.core.override_parser.overrides_parser import OverridesParser
    from hydra._internal.config_loader_impl import ConfigLoaderImpl
    from omegaconf import OmegaConf

    pdb = tmp_path / "target.pdb"
    pdb.write_text("ATOM\n")
    e = dict(entry(tmp_path), target_path=str(pdb))
    item, got = inputs.load_entry(write(tmp_path, {"2nd_target": e}, "e.json"))
    toks = inputs.overrides(item, got)
    parser = OverridesParser.create()
    with pytest.raises(Exception):
        parser.parse_override("++generation.target_dict_cfg.2nd_target.source='x'")
    cfg = OmegaConf.create({"generation": {"task_name": "02_PDL1", "target_dict_cfg": {"02_PDL1": {"source": "x"}}}})
    OmegaConf.set_struct(cfg, True)
    ConfigLoaderImpl._apply_overrides_to_config(parser.parse_overrides(toks), cfg)
    g = cfg.generation
    assert g.task_name == "2nd_target" and isinstance(g.task_name, str) and "02_PDL1" in g.target_dict_cfg
    t = g.target_dict_cfg["2nd_target"]
    assert (
        t.source,
        t.target_filename,
        t.target_path,
        t.target_input,
        list(t.hotspot_residues),
        list(t.binder_length),
        t.pdb_id,
    ) == ("custom", "1st_target", str(pdb), "A1-115", ["A56", "A115"], [80, 80], None)
    cfg2 = OmegaConf.create({"generation": {"target_dict_cfg": {}}})
    ConfigLoaderImpl._apply_overrides_to_config(
        parser.parse_overrides(["++generation.target_dict_cfg={a:{pdb_id:" + inputs.render("it's a b") + "}}"]), cfg2
    )
    assert cfg2.generation.target_dict_cfg["a"].pdb_id == "it's a b"
