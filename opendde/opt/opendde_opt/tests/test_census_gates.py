"""Test that a run is rejected up front if upstream would need to download files."""

import json


from opendde_opt import cli, frozen, settings
from opendde_opt.tests import _stubs


def _flags(*stated):
    import argparse

    ap = argparse.ArgumentParser()
    cli._common_pred(ap)
    return settings.effective(ap.parse_args(["-i", "q", "-o", "o", *stated]), [], _stubs.TREE)


def _root(tmp_path, *present):
    for rel in present:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
    return str(tmp_path)


def _query(tmp_path, chains, name="q"):
    q = tmp_path / f"{name}.json"
    q.write_text(json.dumps([{"name": "t1", "sequences": [{"proteinChain": c} for c in chains], "modelSeeds": [101]}]))
    return str(q)


def test_an_unset_root_and_every_absent_file_is_named(tmp_path):
    q = _query(tmp_path, [{"sequence": "MK", "unpairedMsaPath": __file__}])
    rec = _flags()
    p = frozen.problems(None, q, rec, [])
    assert (
        len(p) == 1
        and "OPENDDE_ROOT_DIR is not set (OpenDDE would use its default root and download the "
        "checkpoint). See README.md"
        in p[0]
        and "OpenDDE would use its default root and download the checkpoint" in p[0]
    )
    root = _root(tmp_path / "w", "checkpoint/opendde.pt")
    p = frozen.problems(root, q, rec, [])
    assert [x.split(" not found")[0] for x in p] == [
        "common/components.cif",
        "common/components.cif.rdkit_mol.pkl",
    ] and all("OpenDDE would download it" in x for x in p)
    assert frozen.problems(_root(tmp_path / "w", *frozen.REQUIRED_FILES), q, rec, []) == []
    # When `tree` is given, CCD files of the wrong size are rejected.
    root = _root(tmp_path / "w", *frozen.REQUIRED_FILES)
    p = frozen.problems(root, q, rec, [], tree=_stubs.TREE)
    assert len(p) == 2 and all("bytes, expected" in x for x in p) and p[0].startswith("common/components.cif in "), p
    sizes = frozen.managed_sizes(_stubs.TREE)
    assert sizes["common/components.cif"] == 490777362 and sizes["common/components.cif.rdkit_mol.pkl"] == 142498117
    assert frozen.problems(_stubs.weights_root(str(tmp_path / "w2")), q, rec, [], tree=_stubs.TREE) == []


def test_a_protein_chain_without_precomputed_msa_is_refused_under_use_msa(tmp_path):
    root = _root(tmp_path / "w", *frozen.REQUIRED_FILES)
    rec = _flags()
    q = _query(tmp_path, [{"sequence": "MK", "unpairedMsaPath": __file__}, {"sequence": "MKV"}])
    p = frozen.problems(root, q, rec, [])
    assert (
        len(p) == 1
        and "sequences[1]" in p[0]
        and "MMseqs2 server" in p[0]
        and "proteinChain has no pairedMsaPath, unpairedMsaPath or msa.precomputed_msa_dir under use_msa=true" in p[0]
    )
    (tmp_path / "pairing.a3m").write_text(">q\nMK\n")
    q2 = _query(
        tmp_path, [{"sequence": "MK", "msa": {"precomputed_msa_dir": str(tmp_path), "pairing_db": "uniref100"}}], "q2"
    )
    assert frozen.problems(root, q2, rec, []) == []
    assert frozen.problems(root, q, _flags("--use_msa", "false", "--sample", "1"), []) == []
    assert frozen.problems(root, q, _flags("--use_msa", "false", "--sample", "1"), ["--use_msa", "true"]) != []


def test_rna_msa_is_refused_and_templates_name_their_preconditions(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path / "nobin"))
    root = _root(tmp_path / "w", *frozen.REQUIRED_FILES)
    q = _query(tmp_path, [{"sequence": "MK", "unpairedMsaPath": __file__}])
    p = frozen.problems(root, q, _flags(), ["--use_template", "true", "--use_rna_msa=true"])
    heads = [x.split(":")[0] for x in p]
    assert heads == [
        "common/release_date_cache.json not found in "
        + root
        + " (OpenDDE would download it under --use_template true)",
        "common/obsolete_to_successor.json not found in "
        + root
        + " (OpenDDE would download it under --use_template true)",
        "kalign not found",
        "task 't1' sequences[0]",
    ], heads
    assert (
        len(
            frozen._rna_problems(
                [
                    {
                        "sequences": [
                            {"rnaSequence": {"sequence": "GC", **given}}
                            for given in ({}, {"unpairedMsaPath": __file__})
                        ]
                    }
                ],
                root,
                [],
            )
        )
        == 1
    )


def test_pred_refuses_before_the_stock_starts(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("OPENDDE_ROOT_DIR", raising=False)
    monkeypatch.delenv("OPENDDE_OPT", raising=False)
    q = _query(tmp_path, [{"sequence": "MK"}])
    rc = cli.main(["pred", "--mode", "off", "-i", q, "-o", str(tmp_path / "o")])
    err = capsys.readouterr().err
    assert (
        rc == cli.EXIT_NOT_ACTIVE
        and "pre-run check failed (2 problem(s) found)" in err
        and "OPENDDE_ROOT_DIR is not set" in err
        and "MMseqs2 server" in err
    )
    assert not (tmp_path / "o" / "opt_manifest.json").exists()
