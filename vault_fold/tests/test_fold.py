# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Test fold.py with a shell script as the kit."""

import hashlib
import json

import fold
import pytest

ALIGNMENT = "#8\t1\n>101\nMATEEFII\n>hit\nMAsTE-FLI\n\0>101\nMATEEFII\n"
KIT = (
    'cd ../../out || exit; echo "$@" $OPENFOLD3_OB0_CKPT; mkdir -p pair/seed_7; for k in $(seq '
    '$MADE); do touch "pair/seed_7/$k"_model.cif; done; exit $CODE'
)


@pytest.fixture
def run(tmp_path, monkeypatch):
    (tmp_path / "openfold3_ob0" / "stock").mkdir(parents=True)
    pin = dict(file="a.a3m", sha256=hashlib.sha256(ALIGNMENT.encode()).hexdigest())
    (tmp_path / "openfold3_ob0" / "stock" / "PINS.json").write_text(json.dumps(dict(weights=pin)))
    (tmp_path / "openfold3_ob0" / "run.sh").write_text(KIT)
    (tmp_path / "a.a3m").write_text(ALIGNMENT)
    (tmp_path / "vault_fold" / "data").mkdir(parents=True)
    monkeypatch.setattr(fold, "HERE", tmp_path / "vault_fold")
    monkeypatch.chdir(tmp_path)

    def run(*words, made=10, code=0):
        monkeypatch.setenv("MADE", str(made))
        monkeypatch.setenv("CODE", str(code))
        return fold.main(["--msa", *words, "--out", "out", "--weights", "a.a3m", "--pairs", "10", "--first-seed", "7"])

    return run


def read_option(option):
    """Return the text of the kit's `option` file."""
    path = fold.Path(fold.Path("out/log.txt").read_text().split(f"{option} ")[1].split(" --")[0])
    return path.read_text()


def test_one_alignment(run, tmp_path):
    assert run("a.a3m") == 0
    msa = tmp_path.resolve() / "out/input/msa_AB/colabfold_main.a3m"
    assert json.loads(read_option("--query-json"))["queries"]["pair"] == dict(
        chains=[
            dict(molecule_type="protein", chain_ids=["A", "B"], sequence="MATEEFII", main_msa_file_paths=[str(msa)])
        ],
        use_msas=True,
        use_main_msas=True,
        use_paired_msas=False,
    )
    assert msa.read_text() == ">101\nMATEEFII\n>hit\nMAsTE-FLI\n"
    assert "seeds: [7, 8]" in read_option("--runner-yaml")
    words = (tmp_path / "out/log.txt").read_text()
    assert "--mode big" in words and f"--use-msa-server false --use-templates false {tmp_path.resolve()}/a.a3m" in words


def test_hh_suites_annotations_are_not_the_query(tmp_path):
    (tmp_path / "b.a3m").write_text(">ss_pred\nCHH\n>ss_conf\n979\n>a\nMKV\n>b\nM-V\n")
    assert fold.read_alignment(tmp_path / "b.a3m", None) == ("MKV", ">a\nMKV\n>b\nM-V\n")


def test_max_rows_counts_different_rows(run, tmp_path):
    (tmp_path / "b.a3m").write_text(">a\nMKV\n>b\nMKV\n>c\nMRV\n>d\nMRI\n")
    assert run("b.a3m", "--max-rows", "2") == 0
    assert (tmp_path / "out/input/msa_AB/colabfold_main.a3m").read_text() == ">a\nMKV\n>c\nMRV\n"


@pytest.mark.parametrize("between", [[], ["--msa"]])
def test_two_alignments(between, run, tmp_path):
    (tmp_path / "b.a3m").write_text(">b\nMKV\n>hit\nMRV\n")
    assert run("a.a3m", *between, "b.a3m") == 0
    chains = json.loads(read_option("--query-json"))["queries"]["pair"]["chains"]
    assert [(chain["chain_ids"], chain["sequence"]) for chain in chains] == [(["A"], "MATEEFII"), (["B"], "MKV")]


def test_no_settings_come_from_beside_the_checkpoint(run, tmp_path, monkeypatch):
    (tmp_path / "runner.yml").touch()
    monkeypatch.setenv("OPENFOLD_CACHE", str(tmp_path))
    (tmp_path / "openfold3_ob0" / "run.sh").write_text('[ -z "$(ls "$OPENFOLD_CACHE")" ] || exit; ' + KIT)
    assert run("a.a3m") == 0


def test_the_checkpoint_is_loaded_as_tensors_alone(run, tmp_path, monkeypatch):
    monkeypatch.setenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "0")
    (tmp_path / "openfold3_ob0" / "run.sh").write_text('[ "$TORCH_FORCE_WEIGHTS_ONLY_LOAD" = 1 ] || exit; ' + KIT)
    assert run("a.a3m") == 0


@pytest.mark.parametrize("mode", ["exact", "fast", "big"])
def test_fast_and_big_use_the_triton_kernels(mode, run, tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_OPT_LEVERS_OFF", "x")
    off = "x" if mode == "exact" else "triatt_provider,trimul_provider,x"
    (tmp_path / "openfold3_ob0" / "run.sh").write_text(f'[ "$MODEL_OPT_LEVERS_OFF" = {off} ] || exit; ' + KIT)
    assert run("a.a3m", "--mode", mode) == 0


@pytest.mark.parametrize("more", ["", "\n"])
def test_a_changed_checkpoint_gets_a_warning(more, run, tmp_path, capsys):
    (tmp_path / "a.a3m").write_text(ALIGNMENT + more)  # a.a3m is also used as the checkpoint.
    assert run("a.a3m") == 0 and ("WARNING" in capsys.readouterr().err) == bool(more)


@pytest.mark.parametrize("made, code", [(9, 0), (10, 3)])
def test_a_failed_run(run, made, code):
    assert run("a.a3m", made=made, code=code) == 1


@pytest.mark.parametrize("line", ["[kit] WARNING of weights", "WARNING: from run.sh", "falling back", "Falling back"])
def test_a_kits_warning_is_shown_once(line, run, tmp_path, capsys):
    routine = "WARNING:library:a message\nfalling back (fallback:c:64x64)"
    (tmp_path / "openfold3_ob0" / "run.sh").write_text(f"echo '{line}\n{routine}\n{line}' >&2\n{KIT}")
    assert run("a.a3m") == 0 and capsys.readouterr().err == line + "\n"


@pytest.mark.parametrize(
    "text", ["", ">a\nMATE\n", ">a\nMA-E\n>b\nMATE\n", ">a\nMATE\n>b\nMAT\n", "#2,2\t1,1\n>a\tb\nMATE\n>a\nMA--\n"]
)
def test_not_an_alignment(run, tmp_path, text):
    (tmp_path / "b.a3m").write_text(text)
    with pytest.raises(SystemExit, match="2"):
        run("b.a3m")
    assert not (tmp_path / "out").exists()
