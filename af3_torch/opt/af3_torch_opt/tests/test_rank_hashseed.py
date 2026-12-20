"""Tests that all ranks of a multi-GPU `big` run share one PYTHONHASHSEED."""

import json
import os

import pytest

from af3_torch_opt import stack
from af3_torch_opt.report import PREFIX, RANKENV_MARK, TAG
from opt_core.mem.rowpair import launch, rankdata

PROBE_TEXT = "rowpair hash seed probe"  # Each rank hashes this string to check that the seeds match.
EXPECT = {None: ("0", "default"), "123": ("123", "inherited"), "random": ("0", "default")}


def _parent_env(preset):
    return {} if preset is None else {rankdata.HASHSEED_ENV: preset}


def _rank_probe(argv):
    """Record this rank's hash seed and str hash.

    Kept at module level so spawn can pickle it.
    """
    from af3_torch_opt import forward

    a = forward.parse_args(argv)
    r = int(launch.rank())
    facts = {
        "rank": r,
        "hashseed": os.environ.get(rankdata.HASHSEED_ENV, ""),
        "str_hash": hash(PROBE_TEXT),
        "tag": os.environ.get(launch.ENV_TAG),
    }
    with open(os.path.join(os.path.dirname(os.path.abspath(a.report)), "rank%d.json" % r), "w", encoding="utf-8") as fh:
        json.dump(facts, fh)
    if r == 0:
        forward._write(a.report, {"items": [], "ok": True, "dtk": bool(a.dtk), "n_gpu": int(a.n_gpu)})
    return 0


def _forward_argv(tmp_path, n_gpu):
    return [
        "--kit", str(tmp_path / "af3t"), "--dtk-home", str(tmp_path / "dtk"), "--params", str(tmp_path / "weights.bin"),
        "--report", str(tmp_path / "forward.json"), "--n-gpu", str(n_gpu),
        "--item", f"a=1={tmp_path / 'batch.npz'}={tmp_path / 'result.npz'}",
    ]


def test_the_relay_mark_is_the_cores_line_under_the_kit_tag():
    assert TAG == "af3-torch-opt" and RANKENV_MARK == f"{PREFIX} RANKENV " == f"[{TAG}] RANKENV "
    assert (
        rankdata.rankenv_line(TAG, {}, 2).startswith(RANKENV_MARK)
        and rankdata.rankenv_line(TAG, {}, 2) == f"{PREFIX} RANKENV hashseed=0 source=default ranks=2"
    )
    assert RANKENV_MARK not in rankdata.rankenv_line("rowpair", {}, 2)


def test_the_model_process_environment_carries_an_exported_hash_seed_and_adds_no_seed_or_tag(box, monkeypatch):
    monkeypatch.delenv(launch.ENV_TAG, raising=False)
    monkeypatch.setenv(rankdata.HASHSEED_ENV, "7")
    for jax in (False, True):
        env = stack.model_process_env(jax=jax)
        assert env[rankdata.HASHSEED_ENV] == "7" and launch.ENV_TAG not in env, jax
    monkeypatch.delenv(rankdata.HASHSEED_ENV)
    for jax in (False, True):
        assert rankdata.HASHSEED_ENV not in stack.model_process_env(jax=jax), jax


def test_the_wrapper_hands_the_kit_tag_and_relays_the_rankenv_line_once(box, monkeypatch, capsys):
    from .test_n_gpu import _pred

    monkeypatch.delenv(launch.ENV_TAG, raising=False)
    rc, err, fwd = _pred(box, monkeypatch, capsys, 2)
    line = rankdata.rankenv_line(TAG, {}, 2)
    lines = err.splitlines()
    assert rc == 0 and fwd["rowpair_tag"] == TAG, (rc, fwd.get("rowpair_tag"))
    assert lines.count(line) == 1, err[-3000:]
    assert lines.index(line) < next(i for i, l in enumerate(lines) if l.startswith(f"{PREFIX} DONE ")), err[-3000:]
    rc1, err1, fwd1 = _pred(box, monkeypatch, capsys, 1)
    assert rc1 == 0 and fwd1["rowpair_tag"] is None and "RANKENV" not in err1, err1[-3000:]


@pytest.mark.parametrize("preset", list(EXPECT))
def test_main_sharded_over_the_real_launcher_starts_every_rank_with_one_hash_seed(tmp_path, monkeypatch, capfd, preset):
    pytest.importorskip("torch")
    from af3_torch_opt import forward

    monkeypatch.setenv(launch.ENV_TAG, TAG)
    if preset is None:
        monkeypatch.delenv(rankdata.HASHSEED_ENV, raising=False)
    else:
        monkeypatch.setenv(rankdata.HASHSEED_ENV, preset)
    real_run_sharded, calls = launch.run_sharded, []

    def spy_run_sharded(n_gpu, entry, *args, **kwargs):
        calls.append(
            {
                "n_gpu": n_gpu,
                "entry": entry,
                "args": args,
                "kwargs": dict(kwargs),
                "hashseed_at_launch": os.environ.get(rankdata.HASHSEED_ENV),
            }
        )
        return real_run_sharded(n_gpu, _rank_probe, *args, backend="gloo", cpu_ok=True, **kwargs)

    monkeypatch.setattr(launch, "run_sharded", spy_run_sharded)
    argv = _forward_argv(tmp_path, 2)
    assert forward.main_sharded(forward.parse_args(argv), argv) == 0
    assert len(calls) == 1, calls
    c = calls[0]
    assert c["n_gpu"] == 2 and c["entry"] is forward._rank_entry and c["args"] == (argv,)
    assert c["kwargs"] == {
        "mode": "big",
        "nccl_timeout_s": forward.RANK_TIMEOUT_S,
        "log_dir": str(tmp_path / "ranks"),
        "return_records": True,
    }, c["kwargs"]
    assert c["hashseed_at_launch"] == preset and os.environ.get(rankdata.HASHSEED_ENV) == preset
    r0, r1 = (json.load(open(tmp_path / f"rank{r}.json", encoding="utf-8")) for r in (0, 1))
    want, source = EXPECT[preset]
    assert (r0["rank"], r1["rank"]) == (0, 1) and r0["tag"] == r1["tag"] == TAG
    assert r0["hashseed"] == r1["hashseed"] == want, (r0, r1)
    assert r0["str_hash"] == r1["str_hash"], (r0, r1)
    line = rankdata.rankenv_line(TAG, _parent_env(preset), 2)
    assert line.startswith(RANKENV_MARK) and f"hashseed={want} source={source}" in line and line.endswith("ranks=2"), (
        line
    )
    err = capfd.readouterr().err
    assert err.count(line) == 1, (line, err[-3000:])
    rep = forward._read(str(tmp_path / "forward.json"))
    assert rep["ok"] is True and rep["world"] == 2 and [r["rank"] for r in rep["ranks"]] == [0, 1], rep
