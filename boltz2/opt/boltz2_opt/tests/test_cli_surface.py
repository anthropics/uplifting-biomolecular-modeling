"""Test that the CLI accepts plain Boltz YAML and rejects unsupported options."""

import pytest

from .. import cli, report as rep, worker
from . import _stubs


def test_pred_takes_a_plain_stock_yaml_and_refuses_unknown_options(tmp_path, monkeypatch, capsys):
    y = _stubs.write_yamls(str(tmp_path), ("plain",))[0]
    text = open(y).read()
    assert "sequences:" in text, "a plain Boltz YAML in stock's schema"
    calls = []
    monkeypatch.setattr(
        worker, "run", lambda mode, yamls, out_dir, seeds, **kw: calls.append((mode, yamls, seeds, sorted(kw))) or 0
    )
    monkeypatch.setenv("BOLTZ2_OPT", "exact")
    assert cli.main(["pred", "--mode", "exact", "--input", y, "--out_dir", str(tmp_path / "o"), "--seed", "7"]) == 0
    assert calls == [("exact", [y], [7], ["allow_partial", "n_gpu", "settings", "unseeded"])], calls
    for gone in (["--no_such_option", "x"],):
        with pytest.raises(SystemExit) as e:
            cli.main(["pred", "--mode", "exact", "--input", y, "--out_dir", str(tmp_path / "o")] + gone)
        assert e.value.code == 2 and "unrecognized arguments" in capsys.readouterr().err
    for gone in (["--no_such_option", "x"],):
        with pytest.raises(SystemExit) as e:
            cli.main(["warm", "--mode", "exact", "--out", str(tmp_path / "w")] + gone)
        assert e.value.code == 2
