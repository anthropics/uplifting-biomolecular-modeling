"""Compare the CLI's `[af3-jax-opt]` output lines with printed_lines.json.

Set PRINTED_LINES_WRITE=1 to regenerate printed_lines.json.
"""

import json
import os
import re

import pytest

from af3_jax_opt import cli, modes, stack

HERE = os.path.dirname(os.path.abspath(__file__))
RECORD = os.path.join(HERE, "printed_lines.json")
PREFIX = "[af3-jax-opt] "

CASES = {
    "exact": ("exact", [], ["exact"], 1),
    "fast": ("fast", [], ["fast"], 1),
    "big_region_fast": ("big", [], ["fast", "big"], 1),
    "big_region_reach": ("big", ["--n_est", "4000"], ["fast", "big"], 1),
    "big_x2": ("big", ["--n_gpu", "2", "--n_est", "4000"], ["fast", "big"], 2),
}


def _mask(line: str, root: str) -> str:
    kit_root = os.path.dirname(os.path.dirname(stack.opt_home()))
    for path, token in (
        (stack.core_dir(), "<CORE>"),
        (os.path.realpath(stack.core_dir()), "<CORE>"),
        (root, "<TMP>"),
        (os.path.realpath(root), "<TMP>"),
        (kit_root, "<KIT>"),
        (os.path.realpath(kit_root), "<KIT>"),
    ):
        line = line.replace(path, token)
    line = re.sub(r"\S*/af3_jax_opt_hook_[A-Za-z0-9_]+", "<HOOK>", line)
    line = re.sub(r"\b[0-9a-f]{12,64}\b", "<H>", line)
    line = re.sub(r"\d{8}T\d{6}(\.\d+)?Z", "<TS>", line)
    line = re.sub(
        r"\b(wall|total_s|lm_s|trunk_s|sampler_s|conf_s|load_s|seconds)=[0-9.]+s?", lambda m: m.group(1) + "=<S>", line
    )
    line = re.sub(r"took [0-9.]+ s(econds)?", "took <S> s", line)
    return _normalise(line)


def _normalise(line: str) -> str:
    line = re.sub(r"(PEAK-NOTE .*?detail=)\S+", r"\1<DETAIL>", line)
    line = line.replace("<KIT>/common/opt_core", "<CORE>")
    line = re.sub(r"\bpid[= ]\d+", "pid=<P>", line)
    line = re.sub(r"(?<![\w<>/.\-])/[A-Za-z0-9._@+\-]+(?:/[A-Za-z0-9._@+\-]+)+", "<PATH>", line)
    return line


def _render(box, capsys, monkeypatch, case: str):
    mode, extra, warm, gpus = CASES[case]
    from .conftest import GPU_H100

    monkeypatch.setattr(stack, "gpu_info", lambda index=0: {**GPU_H100, "count": gpus})
    for m in warm:
        box.warm_cache(mode=m)
    stack._REPORT = None
    stack._LAUNCHED.clear()
    inp = box.input_json("rec", seeds=(1,))
    out = os.path.join(box.root, f"out_{case}")
    rc = cli.main(["pred", "--variant", "p2", "--mode", mode, "--json_path", inp, "--output_dir", out, *extra])
    o = capsys.readouterr()
    lines = [_mask(ln.rstrip(), box.root) for ln in (o.err + o.out).splitlines() if ln.startswith(PREFIX)]
    return {"rc": rc, "lines": lines}


@pytest.mark.skipif("big" not in modes.MODES, reason="the memory mode's rows are not in this tree's mode table")
@pytest.mark.parametrize("case", list(CASES))
def test_printed_lines_are_byte_identical(box, capsys, monkeypatch, case):
    got = _render(box, capsys, monkeypatch, case)
    if os.environ.get("PRINTED_LINES_WRITE"):
        rec = json.load(open(RECORD)) if os.path.exists(RECORD) else {}
        rec[case] = got
        with open(RECORD, "w") as f:
            json.dump(rec, f, indent=1, sort_keys=True)
            f.write("\n")
        return
    rec = json.load(open(RECORD))
    assert case in rec, f"no record for {case}: re-render tests/printed_lines.json"
    want = rec[case]
    assert got["rc"] == want["rc"], (got["rc"], want["rc"], "\n".join(got["lines"][-3:]))
    got_l, want_l = got["lines"], [_normalise(l) for l in want["lines"]]
    assert got_l == want_l, (
        "\n".join(f"- {a}\n+ {b}" for a, b in zip(want_l, got_l) if a != b) + f"\n(len {len(want_l)} vs {len(got_l)})"
    )
