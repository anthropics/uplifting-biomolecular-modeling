"""CPU tests of mode `off` and the pin and device checks, with a fake upstream."""

import json
import os

from .conftest import run_package


def _fake_stock_with_scripts(fake_stock):
    ll = (
        'import argparse, sys\n'
        'ap = argparse.ArgumentParser(); ap.add_argument("--model"); ap.add_argument("--context", default="1ABC2")\n'
        'for k in ("--device", "--rng-seed", "--rng-deterministic", "--fp16", "--sanity"): ap.add_argument(k)\n'
        'a = ap.parse_args()\n'
        'print("loading parameters took 0.10s")\nprint(f"ll_sum={-1.5}")\nprint(f"ll_mean={-0.5}")\nprint("done.")\n'
    )
    sa = (
        'import argparse, sys\n'
        'ap = argparse.ArgumentParser()\n'
        'for k in ("--model", "--context", "--t", "--p", "--rng-seed", '
        '"--num-samples", "--max-length", "--fp16", "--sanity"): ap.add_argument(k)\n'
        'a = ap.parse_args()\n'
        'print("loading parameters took 0.10s")\n'
        'print("sampling")\n'
        'print(a.context)\n'
        'print()\n'
        'print(0)\n'
        'print("1MSEQ2")\n'
        'print("sampling took 0.01s")\n'
        'print("done.")\n'
    )
    (fake_stock / "likelihood.py").write_text(ll)
    (fake_stock / "sample.py").write_text(sa)
    (fake_stock / "tokenizer.json").write_text("{}")
    (fake_stock / "requirements.txt").write_text("")
    (fake_stock / "models" / "progen" / "configuration_progen.py").write_text("")
    return fake_stock


def _weights(tmp_path):
    weights = tmp_path / "weights" / "progen2-small"
    weights.mkdir(parents=True)
    (weights / "pytorch_model.bin").write_bytes(b"x")
    (weights / "config.json").write_text("{}")


def _items(tmp_path, name, rows):
    p = tmp_path / name
    p.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    return p


def test_score_off_outputs(fake_stock, tmp_path):
    sd = _fake_stock_with_scripts(fake_stock)
    _weights(tmp_path)
    out = tmp_path / "pass" / "s"
    items = _items(tmp_path, "items.jsonl", [{"item_id": "ubq", "context": "1MQIF2"}])
    env = {
        "PROGEN2_STOCK_DIR": str(sd),
        "PROGEN2_WEIGHTS": str(tmp_path / "weights"),
        "PROGEN2_RUN_DIR": str(tmp_path / "run"),
        "PROGEN2_OPT": "exact",
        "CUBLAS_WORKSPACE_CONFIG": ":16:8",
    }
    cmd = ["score", "--model", "progen2-small", "--mode", "off", "--input", str(items), "--out_dir", str(out)]
    rc, _, r = run_package(cmd, env, gate_ok=True)  # The fake checkout differs from the pinned files.
    assert rc == 0, r.stderr[-2000:]
    err = r.stderr
    assert "[progen2-opt] NOT ACTIVE: mode off: running the original code (mode=off variant=small)" in err
    assert (
        "[progen2-opt stock] score progen2-small pid=" in err
        and "[progen2-opt stock] ENV-CLEAN ok stripped=" in err
        and "PROGEN2_OPT" in err.split("stripped=")[1].split()[0].split(",")
    )
    # Only kit variables are stripped from the upstream environment.
    assert "CUBLAS_WORKSPACE_CONFIG" not in err.split("stripped=")[1].split()[0]
    assert "[progen2-opt] ready variant=small t=0.10s" in err and "[progen2-opt] item ubq " in err
    assert "[progen2-opt] EXIT mode=off route=score items=1 kit_modules=none" in err
    assert sorted(os.listdir(out)) == ["items"] and os.listdir(out / "items" / "ubq") == ["block.txt"]
    assert open(out / "items" / "ubq" / "block.txt").read() == "ll_sum=-1.5\nll_mean=-0.5\n"


def test_score_off_single_call_is_the_stock_process(fake_stock, tmp_path):
    sd = _fake_stock_with_scripts(fake_stock)
    _weights(tmp_path)
    env = {
        "PROGEN2_STOCK_DIR": str(sd),
        "PROGEN2_WEIGHTS": str(tmp_path / "weights"),
        "PROGEN2_RUN_DIR": str(tmp_path / "run"),
    }
    rc, _, r = run_package(
        ["score", "--model", "progen2-small", "--mode", "off", "--context", "1MQIF2"], env, gate_ok=True
    )
    assert rc == 0, r.stderr[-2000:]
    assert r.stdout == "loading parameters took 0.10s\nll_sum=-1.5\nll_mean=-0.5\ndone.\n", r.stdout
    assert (
        "[progen2-opt stock] ENV-CLEAN ok" in r.stderr
        and "[progen2-opt stock] using a compatibility layer for transformers " in r.stderr
        and "[progen2-opt] item item0000 " in r.stderr
        and "EXIT mode=off route=score items=1 kit_modules=none" in r.stderr
    )
    assert sorted(os.listdir(tmp_path)) == ["run", "stock", "weights"]
    (sd / "likelihood.py").write_text('import sys\nprint("stock says no", file=sys.stderr)\nsys.exit(7)\n')
    rc, _, r = run_package(["score", "--model", "progen2-small", "--mode", "off"], env, gate_ok=True)
    assert rc == 7 and "stock says no" in r.stderr and "item item0000" in r.stderr and "FAILED rc=7" in r.stderr, (
        r.stderr[-800:]
    )


def test_sample_off_items_carry_the_stock_arguments(fake_stock, tmp_path):
    sd = _fake_stock_with_scripts(fake_stock)
    _weights(tmp_path)
    (sd / "sample.py").write_text(
        (sd / "sample.py")
        .read_text()
        .replace('print("sampling")', 'print("ARGV", " ".join(sys.argv[1:]), file=sys.stderr)\nprint("sampling")')
    )
    out = tmp_path / "pass" / "g"
    env = {
        "PROGEN2_STOCK_DIR": str(sd),
        "PROGEN2_WEIGHTS": str(tmp_path / "weights"),
        "PROGEN2_RUN_DIR": str(tmp_path / "run"),
    }
    items = _items(
        tmp_path,
        "gen.jsonl",
        [
            {
                "item_id": "ctx1_L256",
                "context": "1",
                "max_length": 256,
                "num_samples": 1,
                "t": 0.2,
                "p": 0.95,
                "rng_seed": 42,
            },
            {"item_id": "second", "context": "1M", "max_length": 64, "rng_seed": 7},
        ],
    )
    rc, _, r = run_package(
        [
            "sample", "--model", "progen2-small", "--mode", "off", "--fp16", "true",
            "--input", str(items), "--out_dir", str(out),
        ],
        env,
        gate_ok=True,
    )
    assert rc == 0, r.stderr[-2000:]
    assert (
        open(out / "items" / "ctx1_L256" / "block.txt").read() == "1\n\n0\n1MSEQ2\ndone.\n"
        and open(out / "items" / "second" / "block.txt").read() == "1M\n\n0\n1MSEQ2\ndone.\n"
    )
    assert sorted(os.listdir(out)) == ["items"] and sorted(os.listdir(out / "items" / "second")) == ["block.txt"]
    assert (
        "[progen2-opt] item ctx1_L256 " in r.stderr
        and "[progen2-opt] item second " in r.stderr
        and "EXIT mode=off route=sample items=2 kit_modules=none" in r.stderr
    )
    noid = _items(tmp_path, "noid.jsonl", [{"context": "1", "max_length": 32}])
    rc, _, r = run_package(
        [
            "sample", "--model", "progen2-small", "--mode", "off", "--input", str(noid),
            "--out_dir", str(tmp_path / "p3"),
        ],
        env,
        gate_ok=True,
    )
    assert rc == 0 and (tmp_path / "p3" / "items" / "item0000" / "block.txt").is_file(), r.stderr[-1200:]
    rc, _, r = run_package(
        [
            "sample", "--model", "progen2-small", "--mode", "off", "--max-length", "64", "--num-samples", "2",
            "--rng-seed", "7", "--context", "1", "--sanity", "False",
        ],
        env,
        gate_ok=True,
    )
    assert rc == 0 and r.stdout.endswith("sampling\n1\n\n0\n1MSEQ2\nsampling took 0.01s\ndone.\n"), (
        r.stdout,
        r.stderr[-800:],
    )
    assert "ARGV --model progen2-small" in r.stderr, r.stderr
    argv_line = next(l for l in r.stderr.splitlines() if l.startswith("ARGV "))
    assert argv_line.split()[1:] == [
        "--model", "progen2-small", "--sanity", "False", "--rng-seed", "7", "--max-length", "64",
        "--num-samples", "2", "--context", "1",
    ], argv_line


def test_default_mode_is_exact_and_runs_as_off_without_a_gpu(fake_stock, tmp_path):
    """Check that `exact` is the default and continues as `off` with `--device cpu`."""
    from progen2_opt import stack

    sd = _fake_stock_with_scripts(fake_stock)
    _weights(tmp_path)
    base = {
        "PROGEN2_STOCK_DIR": str(sd),
        "PROGEN2_WEIGHTS": str(tmp_path / "weights"),
        "PROGEN2_RUN_DIR": str(tmp_path / "run"),
    }
    items = _items(tmp_path, "items.jsonl", [{"item_id": "ubq", "context": "1MQIF2"}])
    cmd = ["score", "--model", "progen2-small", "--input", str(items), "--out_dir", str(tmp_path / "p" / "s")]
    rc, _, r = run_package(cmd + ["--mode", "off", "--device", "cpu"], base, gate_ok=True)
    assert rc == 0 and "EXIT mode=off route=score items=1 kit_modules=none" in r.stderr, r.stderr[-800:]
    assert open(tmp_path / "p" / "s" / "items" / "ubq" / "block.txt").read() == "ll_sum=-1.5\nll_mean=-0.5\n"
    rc, _, r = run_package(cmd + ["--device", "cpu", "--out_dir", str(tmp_path / "p" / "e")], base, gate_ok=True)
    assert rc == 0 and "WARNING: running the original code (mode off) on the CPU" in r.stderr, r.stderr[-1200:]
    assert (
        f"[progen2-opt] NOT ACTIVE: {stack.DEVICE_CPU_REFUSAL.format(device='cpu')} (mode=exact variant=small "
        f"route=score); {stack.CPU_ESCAPE}"
    ) in r.stderr.splitlines(), r.stderr[-1200:]
    assert (tmp_path / "p" / "e" / "items" / "ubq" / "block.txt").read_text() == "ll_sum=-1.5\nll_mean=-0.5\n"
    assert (
        stack.CPU_ESCAPE == "use --mode off --device cpu to run the original code on the CPU"
        and "the optimizations need an NVIDIA GPU" in stack.DEVICE_CPU_REFUSAL
    )
    if not stack.gpu_info().get("name"):
        rc, _, r = run_package(cmd, base, gate_ok=True)
        assert (
            rc == 3
            and f"[progen2-opt] NOT ACTIVE: {stack.NO_CUDA_REFUSAL} (mode=exact variant=small "
            f"route=score); {stack.CPU_ESCAPE}"
            in r.stderr.splitlines()
        ), r.stderr[-1200:]


def test_pins_gate_notes_a_stack_off_the_pins_and_refuses_a_stock_off_the_pinned_commit(
    fake_stock, tmp_path, monkeypatch
):
    """Check that library version mismatches only warn, but changed upstream files are rejected."""
    from progen2_opt import stack

    p = stack.pins()
    monkeypatch.setattr(
        stack,
        "stack_versions",
        lambda: {"python": "3.13.1", "torch": "9.9.9", "transformers": "0.0.1", "tokenizers": "0.0.2"},
    )
    ok, detail, why = stack.pins_gate(p)
    assert ok and why is None, why
    assert detail["mismatch"] == [
        "python is 3.13.1, tested with 3.12",
        "torch is 9.9.9, tested with 2.8.0",
        "transformers is 0.0.1, tested with 4.57.6",
        "tokenizers is 0.0.2, tested with 0.22.2",
    ], detail["mismatch"]
    assert stack.STACK_NOTE.format(detail="; ".join(detail["mismatch"])) == (
        "the optimizations were tested with other versions (python is 3.13.1, tested with 3.12; torch is 9.9.9, "
        "tested with 2.8.0; transformers is 0.0.1, tested with 4.57.6; tokenizers is 0.0.2, tested with 0.22.2)"
    )
    assert (
        set(detail["files"]) == set(stack.stock_file_pins(p))
        and all(v == "ok" for v in detail["files"].values())
        and 0.0 <= detail["hash_ms"] < 2000.0
    )
    sd = _fake_stock_with_scripts(fake_stock)
    monkeypatch.setenv("PROGEN2_STOCK_DIR", str(sd))
    ok, detail, why = stack.pins_gate(p)
    assert (
        not ok
        and why.startswith("the original ProGen2 files are modified or missing (sample.py: ")
        and "!= 6451430c" in why
        and why.endswith(")")
    ), why
    assert detail["files"]["sample.py"].endswith("!= 6451430c") and detail["files"]["likelihood.py"] != "ok"
    monkeypatch.undo()
    env = {
        "PROGEN2_STOCK_DIR": str(sd),
        "PROGEN2_WEIGHTS": str(tmp_path / "weights"),
        "PROGEN2_RUN_DIR": str(tmp_path / "run"),
    }
    items = _items(tmp_path, "items.jsonl", [{"item_id": "ubq", "context": "1MQIF2"}])
    for mode in ("off", "exact"):
        rc, out, _ = run_package(
            [
                "score", "--model", "progen2-small", "--mode", mode, "--input", str(items),
                "--out_dir", str(tmp_path / "p" / mode),
            ],
            env,
        )
        assert (
            rc == 3
            and "[progen2-opt] NOT ACTIVE: the original ProGen2 files are modified or missing (sample.py: " in out
            and f"(mode={mode} variant=small route=score); " + stack.STOCK_FILES_ESCAPE in out
        ), out[-1200:]
        assert not (tmp_path / "p" / mode / "items" / "ubq").exists()
