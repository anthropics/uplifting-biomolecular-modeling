"""Tests for weights staging, TORCH_HOME, and shared constants."""

import os

import esm_if1_opt
from esm_if1_opt import batched, det, lines, modes, stack


def test_stage_torch_home_links_any_file(tmp_path, monkeypatch):
    th = tmp_path / "th"
    monkeypatch.setenv("TORCH_HOME", str(th))
    monkeypatch.delenv("ESM_IF1_WEIGHTS", raising=False)
    r = stack.stage_torch_home()
    assert (
        r == {"file": stack.WEIGHTS_FILE, "torch_home": str(th), "source": "torch.hub", "hub_entry": "absent"}
        and stack.cache_word(th) == "na"
    )
    # The file need not be the official checkpoint.
    w = tmp_path / "w.pt"
    w.write_bytes(b"not a checkpoint")
    monkeypatch.setenv("ESM_IF1_WEIGHTS", str(w))
    r = stack.stage_torch_home()
    entry = stack.hub_entry(r["torch_home"])
    assert (
        r["hub_entry"] == "linked"
        and os.readlink(entry) == str(w)
        and stack.cache_word(r["torch_home"]) == "hit"
        and not th.exists()
    )
    other = tmp_path / "other.pt"
    other.write_bytes(b"x")
    monkeypatch.setenv("ESM_IF1_WEIGHTS", str(other))
    # A different weights file gets its own link.
    assert os.readlink(stack.hub_entry(stack.stage_torch_home()["torch_home"])) == str(other)
    assert os.readlink(entry) == str(w) and stack.cache_word(r["torch_home"]) == "miss" and not stack.refusal()
    monkeypatch.setenv("ESM_IF1_WEIGHTS", str(tmp_path / "missing.pt"))
    assert "is not a file" in stack.refusal()


def test_relative_torch_home_is_made_absolute(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TORCH_HOME", "rel/th")
    assert stack.torch_home() == os.path.join(str(tmp_path), "rel", "th")
    monkeypatch.delenv("TORCH_HOME")
    monkeypatch.setenv("MODEL_OPT_STATE", "state")
    monkeypatch.setenv("XDG_CACHE_HOME", "empty")
    assert stack.torch_home() == os.path.join(str(tmp_path), "state", "torch_home")


def test_constants_held_equal_across_the_standalone_modules():
    assert (
        lines.UPSTREAM_COMMIT == stack.UPSTREAM_COMMIT
        and lines.PREFIX == "[" + esm_if1_opt.TAG + "]" == "[esm_if1-opt]"
    )
    assert lines.ROUTES == (modes.STOCK, modes.KIT) and lines.TIMING_ENV == stack.TIMING_ENV == "ESM_IF1_TIMING_JSONL"
    assert batched.DEFAULT_SEED == det.DEFAULT_SEED == 37 and batched.DEFAULT_BATCH == 64
    assert stack.MUST_BE_ABSENT_PREFIXES[0] == modes.ENV_MODE == "ESM_IF1_OPT"
