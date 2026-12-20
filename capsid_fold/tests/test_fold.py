# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Tests for fold.py using a stub model."""

import csv
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pytest

import fold
import fold_shell

yaml = pytest.importorskip("yaml")
SEQUENCES = {
    row["pdb"]: row["sequence"]
    for row in csv.DictReader((fold.HERE / "data" / "capsids.tsv").read_text().splitlines(), delimiter="\t")
}
AAV2 = SEQUENCES["1LP3"]
SITES = np.loadtxt(fold.HERE / "data" / "sites.tsv")
APART = np.repeat(SITES, 9, axis=0)  # 60 chains of Gly-Ala, nine atoms each.
COLLAPSED = APART / 1000
ROTATIONS, IMAGES, _ = fold.site_group(SITES)
SHELL = fold.align_to_aav2(AAV2)[0] @ ROTATIONS.swapaxes(1, 2)
SWAPPED = np.concatenate([SHELL[:, :-34], SHELL[IMAGES[:, 52], -34:]], 1)


def digest(*arrays):
    return hashlib.sha256(b"".join(a.tobytes() for a in arrays)).hexdigest()[:16]


def read(path):
    return json.loads(path.read_text())


def read_option(command, option):
    """Load the file passed after `option` in `command`."""
    path = fold.Path(command[command.index(option) + 1])
    return yaml.safe_load(path.read_text())


@pytest.fixture
def argv(tmp_path, monkeypatch):
    def make(model, *options, sequence="GA"):
        monkeypatch.setattr(
            fold.importlib.metadata, "version", lambda name: "0.5.0" if model == "openbind0" else "0.4.1"
        )
        (tmp_path / "in.a3m").write_text(f">query\n{sequence}\n>hit\n-{sequence[1:]}\n")
        (tmp_path / "weights.pt").touch()
        weights = tmp_path if model == "esmfold2" else tmp_path / "weights.pt"
        return [
            "--model", model, "--msa", str(tmp_path / "in.a3m"), "--out", str(tmp_path / "out"),
            "--weights", str(weights), *options,
        ]

    return make


@pytest.fixture
def stand_in(monkeypatch):
    """Stub run_model to save the given samples, two per seed."""

    def install(*frames, code=0):
        def run_model(command, env, out):
            (out / "log.txt").write_text("the model's last line\n")
            for seed, pair in zip(read(out / "input" / "sampler.json")["seeds"], zip(frames[::2], frames[1::2])):
                np.save(out / f"seed_{seed}.npy", np.float32(pair).reshape(2, 60, -1, 3))
            return code

        monkeypatch.setattr(fold, "run_model", run_model)

    return install


@pytest.mark.parametrize("template", [False, True])
@pytest.mark.parametrize("model", ["openfold3", "openbind0"])
def test_openfold_inputs_are_those_of_the_reported_runs(model, template, argv, tmp_path, monkeypatch):
    for name in ("OPENFOLD3_OPT", "OPENFOLD3_OB0_OPT"):
        monkeypatch.setenv(name, "fast")
    command, env = fold.prepare(fold.parse_args(argv(model, *["--template"] * template, sequence=AAV2)))
    config = read(tmp_path / "out" / "input" / "sampler.json")
    assert digest(np.repeat(np.float32(config["sites"]), sum(config["atoms"]), axis=0)) == "dd78283bf09743f4"
    assert config["seeds"] == [67000] and config["search_sites"] == 11 and bool(config["template"]) == template
    assert read_option(command, "--query-json") and read_option(command, "--runner-yaml")["experiment_settings"][
        "seeds"
    ] == [42]
    assert command[command.index("--use-msa-server") + 1] == "false"
    assert "OPENFOLD3_OPT" not in env and "OPENFOLD3_OB0_OPT" not in env
    assert not template or digest(*np.load(config["template"]).values()) == "7d44fcbbd4da12a5"


def test_the_template_is_aligned_and_an_insert_is_masked(argv, tmp_path):
    fold.prepare(fold.parse_args(argv("openfold3", "--template", sequence=SEQUENCES["6NXE"])))
    assert (
        digest(*np.load(read(tmp_path / "out" / "input" / "sampler.json")["template"]).values()) == "8b4da095d9499bf3"
    )


def test_esmfold2_inputs_are_those_of_the_reported_runs(argv, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", "elsewhere")
    command, env = fold.prepare(args := fold.parse_args(argv("esmfold2", sequence=AAV2)))
    config = read(tmp_path / "out" / "input" / "sampler.json")
    assert digest(IMAGES[:, config["window"]].astype("<i8")) == "a5c93b37359e3fec"
    assert config["seeds"] == [67001, 67002] and command[command.index("--seeds") + 1] == "44"
    assert env["HF_HOME"] == str(args.weights)
    assert os.path.isfile(os.path.join(env["PYTHONPATH"].split(os.pathsep)[0], "sitecustomize.py"))


def test_the_callers_settings_add_to_ours(monkeypatch):
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "expandable_segments:False")
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    assert fold_shell.environment(fold.HERE)["PYTORCH_CUDA_ALLOC_CONF"].endswith(",expandable_segments:False")
    for theirs, kept in (("max_split_size_mb:128", False), ("expandable_segments:False,max_split_size_mb:128", True)):
        monkeypatch.setenv("PYTORCH_ALLOC_CONF", theirs)
        assert fold.allocator_settings() == "expandable_segments:True" + f",{theirs}" * kept


def test_a_lone_sequence_is_refused(tmp_path):
    (tmp_path / "in.fasta").write_text(">query\nGADG\n")
    with pytest.raises(ValueError, match="not an alignment"):
        fold.read_alignment(tmp_path / "in.fasta")


def test_an_alignment_of_different_chains_is_refused(tmp_path):
    (tmp_path / "in.a3m").write_text("#2,2\t1,1\n>101\t102\nGADG\n>101\nGA--\n")
    with pytest.raises(ValueError, match="different chains"):
        fold.read_alignment(tmp_path / "in.a3m")


def test_a_chain_that_the_sites_do_not_suit_gets_a_warning(capsys):
    assert fold.check_chain("K" * 4 + AAV2 + "K" * 20, "x") == slice(None) and not capsys.readouterr().err
    assert fold.check_chain("K" * 5 + AAV2, "x") == slice(None) and "5 residues" in capsys.readouterr().err
    assert fold.check_chain(AAV2 + "K" * 30, "x") == slice(None) and "30 residues" in capsys.readouterr().err
    assert (
        fold.check_chain("K" * 31 + AAV2, "x").tolist() == [False] * 31 * 9 + [True] * 4151
        and "31 residues" in capsys.readouterr().err
    )
    assert fold.check_chain(AAV2[::-1], "x") == slice(None) and "not look like an AAV" in capsys.readouterr().err


@pytest.mark.parametrize("pdb, warned", [("9P4P", True), ("7THR", False)])
def test_a_short_insert_gets_a_warning_and_a_natural_loop_does_not(pdb, warned, capsys):
    assert fold.check_chain(SEQUENCES[pdb], "x") == slice(None) and ("WARNING" in capsys.readouterr().err) == warned


@pytest.mark.parametrize("start", ["#4\t1\n", "", " ", chr(0xFEFF), ">ss_pred PSIPRED\nCHHC\n>ss_conf\n9779\n"])
def test_an_alignment_keeps_its_query_and_loses_repeated_rows(start, tmp_path):
    (tmp_path / "in.a3m").write_text(
        start + ">101\nGADG\n>hit\t7\nG-aDG\n\0>101\nGADG\n>again\nG-DG\n\n", encoding="utf-8"
    )
    assert fold.read_alignment(tmp_path / "in.a3m") == ("GADG", ">101\nGADG\n>hit\t7\nG-aDG\n")


@pytest.mark.parametrize(
    "model, options, sequence, words",
    [
        ("esmfold2", [], "GAX", "standard amino acids"),
        ("esmfold2", [], "G-A", "standard amino acids"),
        ("esmfold2", [], "", "standard amino acids"),
        ("esmfold2", [], "GA\n>other\nGAD", "not an alignment"),
        ("esmfold2", ["--template"], "GA", "do not apply"),
        ("openfold3", ["--weights", "missing.pt"], "GA", "Could not find weights"),
        ("openfold3", ["--model", "openbind0"], "GA", "needs openfold3 0.5.0"),
        ("openfold3", ["--out", str(fold.HERE)], "GA", "not an empty directory"),
    ],
)
def test_bad_arguments_are_refused(model, options, sequence, words, argv, capsys):
    with pytest.raises(SystemExit) as stop:
        fold.parse_args(argv(model, *options, sequence=sequence))
    assert stop.value.code == 2 and words in capsys.readouterr().err


def test_close_pairs_equal_a_count_over_all_pairs():
    rng = np.random.default_rng(0)
    xyz, chain = rng.integers(0, 15, (300, 3)).astype(float), np.arange(300) // 75
    distance = np.linalg.norm(xyz[:, None] - xyz[None], axis=2)
    assert fold.close_pairs(xyz.reshape(4, 75, 3)) == ((distance < 3) & (chain[:, None] < chain[None])).sum() > 0


def test_esmfold2_takes_the_sample_with_the_fewest_close_pairs(argv, stand_in, tmp_path):
    stand_in(COLLAPSED, COLLAPSED, APART, APART + 1)
    assert fold.main(argv("esmfold2")) == 0
    result = read(tmp_path / "out" / "result.json")
    every_pair = 120 * 118 // 2
    assert [(s["seed"], s["close_pairs"]) for s in result["samples"]] == [
        (67001, every_pair),
        (67001, every_pair),
        (67002, 0),
        (67002, 0),
    ]
    assert result["chosen"] == "sample_2.cif" and not result["overlap"]
    rows = [
        line.split() for line in (tmp_path / "out" / "chosen.cif").read_text().splitlines() if line.startswith("ATOM")
    ]
    assert np.allclose(np.array([row[10:13] for row in rows], float), APART, atol=1e-3)
    assert [row[3] for row in rows[:9]] == "N CA C O N CA C O CB".split() and len({row[6] for row in rows}) == 60


@pytest.mark.parametrize("first, code", [(APART, 0), (COLLAPSED, 3)])
def test_openfold_takes_the_first_sample_and_says_if_it_overlaps(first, code, argv, stand_in, tmp_path):
    stand_in(first, APART)
    assert fold.main(argv("openfold3")) == code
    result = read(tmp_path / "out" / "result.json")
    assert result["chosen"] == "sample_0.cif" and result["overlap"] == (code == 3)


def test_a_tail_is_left_out_with_a_warning_unless_it_is_wanted(argv, stand_in, tmp_path, capsys):
    for sequence in ("K" * (fold.TAIL - 1) + AAV2, AAV2[:9] + "K" * 25 + AAV2[9:], "K" * 99 + AAV2[:40] + AAV2[:39:-1]):
        assert fold.parse_args(words := argv("openfold3", sequence=sequence)).sequence == sequence
    tail = "K" * fold.TAIL
    (tmp_path / "in.a3m").write_text(
        f">query\n{tail}{AAV2}\n>same\n-{tail[1:]}{AAV2}\n>hit\nkKgg{tail[1:]}qq-k{AAV2[1:]}\n"
    )
    assert fold.parse_args(words).alignment == f">query\n{AAV2}\n>hit\n-k{AAV2[1:]}\n"
    assert fold.parse_args([*words, "--keep-tail"]).sequence == tail + AAV2
    assert f"has {fold.TAIL} residues before" in capsys.readouterr().err
    pipe, end = os.pipe()
    with open(end, "w") as fh:
        fh.write(f">query\n{tail}{AAV2}\n>same\n-{tail[1:]}{AAV2}\n")
    stand_in(*[np.repeat(SHELL, [len(fold.ATOMS[letter]) for letter in AAV2], axis=1).reshape(-1, 3)] * 2)
    assert (
        fold.main([*words[:3], f"/dev/fd/{pipe}", *words[4:]]) == 0
        and read(tmp_path / "out" / "result.json")["left_out"] == fold.TAIL
    )
    # Residues keep the input's numbering.
    assert (tmp_path / "out" / "chosen.cif").read_text().endswith(f" {len(tail + AAV2)} BH 1\n#\n")


def test_six_chain_windows_also_leave_out_a_tail(argv, tmp_path, monkeypatch):
    xyz = np.repeat(SHELL, [len(fold.ATOMS[letter]) for letter in AAV2], axis=1).reshape(-1, 3)
    monkeypatch.setattr(fold, "run_model", lambda *_: np.savez(tmp_path / "out" / "seed_0.npz", xyz=xyz, rank_score=3))
    assert fold_shell.main(argv("openfold3", "--seeds", "0", sequence="K" * 40 + AAV2)[2:]) == 0
    assert (tmp_path / "out" / "chosen.cif").read_text().endswith(f" {40 + len(AAV2)} BH 1\n#\n")


def test_a_shell_is_compared_with_aav2_in_any_frame_and_order():
    rng = np.random.default_rng(0)
    turn, order = fold.kabsch(*rng.normal(size=(2, 9, 3)))[0], rng.permutation(60)
    one_swapped, one_moved = np.r_[SHELL[:-1], SWAPPED[-1:]], np.r_[SHELL[:-1], SHELL[-1:] + 10]
    for shell, unlike in (
        (SHELL * 0.96, True), (SHELL * 0.98, False), (SHELL * 1.04, False), (SHELL * 1.07, True),
        (one_swapped, True), (one_moved, True), (-SHELL, True), (SHELL * np.nan, True),
    ):
        assert fold.unlike_aav2(shell[order] @ turn + 50, AAV2) == unlike
    assert not fold.unlike_aav2(SWAPPED, AAV2[::-1])


def test_a_tail_gets_a_warning_and_its_chance_matches_do_not_count(tmp_path, capsys):
    sequence, ca = AAV2[:8] + "K" * 40 + AAV2[8:], np.concatenate([SHELL[:, :48] / 10, SHELL[:, 8:]], 1)
    fold.write_cif(
        tmp_path / "tail.cif",
        np.repeat(ca, [len(fold.ATOMS[letter]) for letter in sequence], axis=1),
        sequence,
        "no model",
    )
    assert fold.check_capsid(tmp_path / "tail.cif") == 0 and "40 residues" in capsys.readouterr().err


def test_a_wrong_shell_without_clashes_exits_with_3(argv, stand_in, tmp_path, capsys):
    stand_in(
        *(np.repeat(ca, [len(fold.ATOMS[letter]) for letter in AAV2], axis=1).reshape(-1, 3) for ca in (SWAPPED, SHELL))
    )
    assert fold.main(argv("openfold3", sequence=AAV2)) == 3 and "not arranged like" in capsys.readouterr().err
    result = read(tmp_path / "out" / "result.json")
    assert (
        [s["unlike_aav2"] for s in result["samples"]] == [True, False]
        and result["chosen"] == "sample_0.cif"
        and not result["overlap"]
    )
    assert [fold.check_capsid(tmp_path / "out" / s["file"]) for s in result["samples"]] == [3, 0]


def test_a_wide_shell_gets_a_warning(argv, stand_in, capsys):
    stand_in(
        *(
            np.repeat(SHELL * size, [len(fold.ATOMS[letter]) for letter in AAV2], axis=1).reshape(-1, 3)
            for size in (1.03, 1.01)
        )
    )
    assert fold.main(argv("openbind0", sequence=AAV2)) == 0
    assert "sample_0.cif is 3.0% wider" in (said := capsys.readouterr().err) and "sample_1.cif" not in said


@pytest.mark.parametrize(
    "frames, code, options, words",
    [
        ([], -9, [], "exited with code -9"),
        ([APART, APART], 0, ["--seeds", "1", "2"], "2 of 4 samples"),
        ([APART, APART * np.nan], 0, [], "NaN or infinite"),
        ([APART, APART], 1, [], "the model's last line"),
    ],
)
def test_a_failed_run_chooses_nothing(frames, code, options, words, argv, stand_in, tmp_path, capsys):
    stand_in(*frames, code=code)
    assert fold.main(argv("openfold3", *options)) == 1
    assert words in capsys.readouterr().err and not (tmp_path / "out" / "chosen.cif").exists()


def test_ctrl_c_keeps_the_finished_samples(argv, stand_in, tmp_path, monkeypatch):
    stand_in(APART, APART)

    def interrupted(*arguments, first_seed=fold.run_model):
        first_seed(*arguments)
        raise KeyboardInterrupt

    monkeypatch.setattr(fold, "run_model", interrupted)
    with pytest.raises(KeyboardInterrupt):
        fold.main(argv("esmfold2"))
    assert {path.name for path in tmp_path.glob("out/*.cif")} == {"sample_0.cif", "sample_1.cif"}


def test_a_second_alignment_is_not_dropped_in_silence(argv, tmp_path):
    with pytest.raises(SystemExit, match="2"):
        fold.parse_args(argv("esmfold2", "--msa", str(tmp_path / "in.a3m")))


def test_the_model_imports_nothing_from_its_output(tmp_path):
    (tmp_path / "json.py").write_text("raise SystemExit(9)")
    assert fold.run_model([sys.executable, "-S", "-c", "import json"], {}, tmp_path) == 0


def test_the_chosen_sample_is_not_written_through_a_link(tmp_path):
    (tmp_path / "chosen.part").symlink_to("elsewhere")
    with pytest.raises(FileExistsError):
        fold.write_chosen(tmp_path / "sample_0.cif")


def test_a_hang_up_lets_the_script_clean_up(tmp_path):
    program = (
        "import fold, sys\n"
        "try: fold.run_model(['sh', '-c', 'kill -HUP $PPID; exec sleep 9'], {}, out := fold.Path(sys.argv[1]))\n"
        "finally: (out / 'kept').touch()"
    )
    subprocess.run([sys.executable, "-c", program, tmp_path], cwd=fold.HERE)
    assert (tmp_path / "kept").exists()


def test_the_log_has_everything_and_the_terminal_the_progress(tmp_path, capsys):
    program = "print('[capsid-window] STEP 1/200', flush=True); raise SystemExit('failed')"
    assert fold.run_model([sys.executable, "-S", "-c", program], dict(os.environ), tmp_path) == 1
    assert (tmp_path / "log.txt").read_text() == "[capsid-window] STEP 1/200\nfailed\n"
    assert capsys.readouterr().out == "[capsid-window] STEP 1/200\n"


def test_sigterm_ends_a_model_that_ignores_it(tmp_path):
    program = "trap '' TERM; seq 100000; kill -TERM $PPID; exec sleep 20"  # seq blocks until run_model reads the pipe.
    assert fold.run_model(["bash", "-c", program], dict(os.environ), tmp_path) == -9
