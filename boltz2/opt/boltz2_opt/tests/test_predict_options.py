"""Check that `boltz predict` options reach upstream's command and the worker."""

import json
import os
import re

import pytest

from .. import manifest as mf
from .. import cli, modes, report as rep, settings, stack, worker
from . import _stubs

BASES = ("bz_worker_lev.py", "bz_worker_levf2.py")


def _ckpt(tmp_path, name="my.ckpt"):
    p = tmp_path / name
    p.write_text("x")
    return str(p)


def test_the_stock_command_carries_every_option_verbatim_in_the_callers_order(tmp_path, monkeypatch):
    monkeypatch.setenv("BOLTZ_CACHE", "/cache")
    y = _stubs.write_yamls(str(tmp_path), ("a",))[0]
    ck = _ckpt(tmp_path)
    ack = _ckpt(tmp_path, "aff.ckpt")
    argv = [
        "pred", "--mode", "off", "--input", y, "--out_dir", str(tmp_path / "o"), "--use_msa_server",
        "--msa_server_url", "http://msa", "--msa_pairing_strategy", "complete",
        "--preprocessing-threads", "4", "--checkpoint", ck, "--method", "x-ray diffraction",
        "--write_embeddings", "--subsample_msa", "--num_subsampled_msa", "12", "--max_msa_seqs", "64",
        "--use_potentials", "--affinity_mw_correction", "--sampling_steps_affinity", "7",
        "--diffusion_samples_affinity", "2", "--affinity_checkpoint", ack, "--num_workers", "3",
    ]
    a = cli.build_parser().parse_args(argv)
    a.knob_order = cli.knob_order(argv)
    cmd, _env = cli.stock_command(a.input[0], a.out_dir, cli.knob_flags(a), [], a.knob_order, None)
    tail = cmd[cmd.index("predict") + 2 :]
    assert tail[:2] == ["--out_dir", str(tmp_path / "o")]
    assert tail[2:] == [
        "--use_msa_server", "--msa_server_url", "http://msa", "--msa_pairing_strategy", "complete",
        "--preprocessing-threads", "4", "--checkpoint", ck, "--method", "x-ray diffraction", "--write_embeddings",
        "--subsample_msa", "--num_subsampled_msa", "12", "--max_msa_seqs", "64", "--use_potentials",
        "--affinity_mw_correction", "--sampling_steps_affinity", "7", "--diffusion_samples_affinity", "2",
        "--affinity_checkpoint", ack, "--num_workers", "3",
    ], tail
    # A missing checkpoint is rejected before anything runs, as in boltz.
    with pytest.raises(ValueError, match="--checkpoint '/nope.ckpt': no such file or directory"):
        settings.given({"checkpoint": "/nope.ckpt"})
    try:
        from boltz.data import const as _const
    except ImportError:
        _const = None
    if _const is not None:
        with pytest.raises(ValueError, match=r"Method x-ray not supported\. Supported: \["):
            settings.given({"method": "x-ray"})
        assert settings.given({"method": "X-RAY DIFFRACTION"}) == {"method": "X-RAY DIFFRACTION"}
    assert (
        settings.stock_argv({}) == []
        and settings.flag("preprocessing_threads") == "--preprocessing-threads"
        and cli.knob_order(["--preprocessing-threads", "2"]) == ["preprocessing_threads"]
    )
    main = open(os.path.join(stack.tree_dir(), "stock", "src", "boltz", "main.py")).read()
    for k in settings.KNOB_NAMES:
        assert f'"{settings.flag(k)}",' in main, k
    d = settings.stock_defaults()
    assert (
        d["msa_server_url"],
        d["msa_pairing_strategy"],
        d["num_subsampled_msa"],
        d["sampling_steps_affinity"],
        d["diffusion_samples_affinity"],
        d["max_msa_seqs"],
    ) == ("https://api.colabfold.com", "greedy", 1024, 200, 5, 8192)
    for k in ("use_msa_server", "use_potentials", "affinity_mw_correction", "subsample_msa", "write_embeddings"):
        assert re.search(r'"--%s",(?:(?!@click).)*?is_flag=True' % k, main, re.S) and d[k] is False, k


def test_the_worker_route_forwards_each_option_to_the_workers_one_site(tmp_path, monkeypatch, capsys):
    _stubs.gated_ok(monkeypatch)
    _stubs.install_fake_stage(monkeypatch)
    seen = []
    real = stack.worker_command
    monkeypatch.setattr(stack, "worker_command", lambda *a, **k: seen.append((a, k)) or real(*a, **k))
    ys = _stubs.write_yamls(str(tmp_path), ("a",))
    ck = _ckpt(tmp_path)
    ack = _ckpt(tmp_path, "aff.ckpt")
    opts = {
        "use_msa_server": True,
        "msa_server_url": "http://msa",
        "msa_pairing_strategy": "complete",
        "preprocessing_threads": 4,
        "max_msa_seqs": 64,
        "checkpoint": ck,
        "method": "x-ray diffraction",
        "write_embeddings": True,
        "subsample_msa": True,
        "num_subsampled_msa": 12,
        "affinity_mw_correction": True,
        "sampling_steps_affinity": 7,
        "diffusion_samples_affinity": 2,
        "affinity_checkpoint": ack,
        "num_workers": 3,
    }
    rc = worker.run("fast", ys, str(tmp_path / "o"), [0], settings=opts)
    text = capsys.readouterr().out
    assert rc == 0, text
    b = json.load(
        open(
            [
                os.path.join(dp, f)
                for dp, _, fn in os.walk(tmp_path / "o" / "_kit")
                for f in fn
                if f.startswith("batch_")
            ][0]
        )
    )
    assert b["checkpoint"] == os.path.abspath(ck), (
        "the caller's --checkpoint must be passed to the worker as its checkpoint (Boltz2.load_from_checkpoint)"
    )
    assert b["options"] == {
        "method": "x-ray diffraction",
        "write_embeddings": True,
        "use_msa_server": True,
        "msa_server_url": "http://msa",
        "msa_pairing_strategy": "complete",
        "preprocessing_threads": 4,
        "max_msa_seqs": 64,
        "subsample_msa": True,
        "num_subsampled_msa": 12,
        "affinity": {
            "affinity_mw_correction": True,
            "sampling_steps_affinity": 7,
            "diffusion_samples_affinity": 2,
            "affinity_checkpoint": os.path.abspath(ack),
        },
    }, b["options"]
    nw = lambda c: c[1]["num_workers"] if "num_workers" in c[1] else (c[0][4] if len(c[0]) > 4 else None)  # noqa: E731
    n1 = len(seen)
    assert n1 >= 1 and all(nw(c) == 3 for c in seen), (
        "the caller's --num_workers must be passed to the worker command (its DataLoader)"
    )
    cmd = stack.worker_command("b.json", "big", 1, "flags", 3)
    assert (
        cmd[cmd.index("--num_workers") + 1] == "3"
        and stack.worker_command("b.json", "big")[stack.worker_command("b.json", "big").index("--num_workers") + 1]
        == modes.WORKER_ARGS["num_workers"]
    )
    active = [l for l in text.splitlines() if l.startswith("[boltz2-opt] ACTIVE ")][0]
    for word in (
        "num_workers=3", "checkpoint=", "method=x-ray diffraction", "subsample_msa=1", "num_subsampled_msa=12",
        "sampling_steps_affinity=7", "max_msa_seqs=64", "write_embeddings=1",
    ):
        assert word in active, (word, active)
    assert " state=off " not in text
    m = mf.LAST
    assert (
        m["settings"]["options"]["affinity_mw_correction"] is True
        and m["settings"]["run_off"] == {}
        and m["settings"]["num_workers"] == 3
    )
    rep.reset_tally()
    seen.clear()
    rc = worker.run("fast", ys, str(tmp_path / "o2"), [0])
    b = json.load(
        open(
            [
                os.path.join(dp, f)
                for dp, _, fn in os.walk(tmp_path / "o2" / "_kit")
                for f in fn
                if f.startswith("batch_")
            ][0]
        )
    )
    assert (
        rc == 0
        and b["options"] == {"affinity": {}}
        and b["checkpoint"].endswith("boltz2_conf.ckpt")
        and seen
        and all(nw(c) is None for c in seen)
    )
    big = settings.worker_settings("big", {"use_potentials": True})
    assert big["run_off"] == {} and big["options"] == {"use_potentials": True}


@pytest.mark.parametrize("base", BASES)
def test_the_worker_states_each_option_once_at_upstreams_site(base):
    src = open(stack.kit_path(f"forward/trunk_levers/src/{base}")).read()
    assert 'OPTS = B.get("options") or {}' in src
    assert (
        'MSAModuleArgs(subsample_msa=bool(OPTS.get("subsample_msa", False)), '
        'num_subsampled_msa=int(OPTS.get("num_subsampled_msa", 1024)), use_paired_feature=True)' in src
    )
    # Follows main.py:1310-1311.
    assert (
        'steering_args.fk_steering = steering_args.physical_guidance_update = bool(OPTS.get("use_potentials", False))'
        in src
    )
    assert src.count('override_method=OPTS.get("method")') == 2 and "override_method=None" not in src
    assert (
        'write_embeddings=bool(OPTS.get("write_embeddings", False))' in src
        and '**(OPTS.get("affinity") or {})' in src
        and 'CKPT = B["checkpoint"]' in src
    )
    i = src.index("PROCESS_INPUTS_KW = dict(")
    j = src.index("\n", src.index("\n", i) + 1)
    for OPTS, want in (
        (
            {},
            dict(
                use_msa_server=False,
                msa_server_url="https://api.colabfold.com",
                msa_pairing_strategy="greedy",
                preprocessing_threads=1,
                max_msa_seqs=8192,
                boltz2=True,
            ),
        ),
        (
            {"use_msa_server": True, "max_msa_seqs": 64, "method": "nmr"},
            dict(
                use_msa_server=True,
                msa_server_url="https://api.colabfold.com",
                msa_pairing_strategy="greedy",
                preprocessing_threads=1,
                max_msa_seqs=64,
                boltz2=True,
            ),
        ),
    ):
        ns = {"OPTS": OPTS}
        exec(src[i:j], ns)
        # Upstream's process_inputs arguments: defaults or the caller's values.
        assert ns["PROCESS_INPUTS_KW"] == want, (base, OPTS, ns["PROCESS_INPUTS_KW"])


def test_use_potentials_on_exact_and_fast_takes_the_graphed_sampler_and_the_hoist_off_by_name(
    tmp_path, monkeypatch, capsys
):
    assert modes.run_drops_for("exact", {"use_potentials": True}) == {
        "rollout": "use_potentials",
        "align_aligncap": "use_potentials",
        "dit_hoist": "use_potentials",
        "dit_par": "use_potentials",
        "dit_mask": "use_potentials",
        "dit_sba": "use_potentials",
        "dit_smx": "use_potentials",
        "dit_glue": "use_potentials",
    }
    assert modes.run_drops_for("fast", {"use_potentials": True}) == {
        "rollout": "use_potentials",
        "align_jacobi64": "use_potentials",
        "dit_fused": "use_potentials",
        "dit_hoist": "use_potentials",
    }, "fast: the fused bf16 step and in-graph Kabsch must be disabled along with graphed sampling"
    assert modes.run_drops_for("big", {"use_potentials": True}) == {}, (
        "big carries no roll-out, rider or hoist: nothing further leaves"
    )
    assert (
        {}
        == modes.run_drops_for("exact", {})
        == modes.run_drops_for("exact", {"use_potentials": False})
        == modes.run_drops_for("big", {})
    )
    tabled = modes.resolve("exact")
    _stubs.gated_ok(monkeypatch)
    _stubs.install_fake_stage(monkeypatch)
    ys = _stubs.write_yamls(str(tmp_path), ("a",))
    try:
        rc = worker.run("exact", ys, str(tmp_path / "o"), [0], settings={"use_potentials": True})
        text = capsys.readouterr().out
        assert rc == 0, text
        row = modes.resolve("exact")
        OFF = {
            "rollout": "use_potentials",
            "align_aligncap": "use_potentials",
            "dit_hoist": "use_potentials",
            "dit_par": "use_potentials",
            "dit_mask": "use_potentials",
            "dit_sba": "use_potentials",
            "dit_smx": "use_potentials",
            "dit_glue": "use_potentials",
        }
        assert row["run_off"] == OFF and not set(OFF) & set(row["levers"])
        assert (
            "BOLTZ_SAMPLER_ROLLOUT" not in row["env"]
            and "BOLTZ_SAMPLER_ALIGN" not in row["env"]
            and "BOLTZ_DIT_HOIST" not in row["env"]
            and "BOLTZ_DIT_EXACT" not in row["env"]
            and "sampler" not in row["attach"]
            and "ditexact" not in row["attach"]
            and row["env"]["BOLTZ_LEVERS"] == tabled["env"]["BOLTZ_LEVERS"]
        ), "every trunk optimization must stay enabled"
        lines = [l for l in text.splitlines() if l.startswith("[boltz2-opt] LEVER ")]
        off = [l for l in lines if " state=off " in l]
        assert (
            [l.split()[2] for l in off] == [f"name={n}" for n in OFF]
            and all(" reason=use_potentials " in l for l in off)
            and "[boltz2-opt] LEVER name=dit_hoist state=off reason=use_potentials "
            "impl=forward/dit_hoist/src/boltz_dit_hoist.py origin=kit strategy=LOCAL.step_invariant_hoist"
            in off
        ), off
        assert [l.split()[2] for l in lines if " state=on " in l] == [
            f"name={n}" for n in tabled["levers"] if n not in OFF
        ], "the other optimizations must report enabled"
        active = [l for l in text.splitlines() if l.startswith("[boltz2-opt] ACTIVE ")][0]
        assert "graph_sampler" not in active and "use_potentials=1" in active
        b = json.load(
            open(
                [
                    os.path.join(dp, f)
                    for dp, _, fn in os.walk(tmp_path / "o" / "_kit")
                    for f in fn
                    if f.startswith("batch_")
                ][0]
            )
        )
        m = mf.LAST
        assert b["options"]["use_potentials"] is True and m["settings"]["run_off"] == modes.run_drops_for(
            "exact", {"use_potentials": True}
        )
        assert "BOLTZ_GRAPH_DIFFUSION" not in m["report"]["env"] and m["report"]["levers_applied"] == row["levers"]
        rep.reset_tally()
        rc = worker.run("exact", ys, str(tmp_path / "o2"), [0])
        assert rc == 0 and modes.resolve("exact") == tabled and " state=off " not in capsys.readouterr().out
    finally:
        modes.set_run_drops(None)
    # With 2 in parallel, 3 samples give chunks [2, 1].
    eff = settings.worker_settings("exact", {"diffusion_samples": 3, "max_parallel_samples": 2})
    assert {l: eff["run_off"].get(l) for l in ("rollout", "dit_hoist")} == {
        "rollout": "distinct_sample_chunks",
        "dit_hoist": "distinct_sample_chunks",
    }
    assert (
        settings.worker_settings("exact", {"diffusion_samples": 3, "max_parallel_samples": 2, "use_potentials": True})[
            "run_off"
        ]["rollout"]
        == "use_potentials"
    ), "the first option that disables an optimization must be given as the reason"
