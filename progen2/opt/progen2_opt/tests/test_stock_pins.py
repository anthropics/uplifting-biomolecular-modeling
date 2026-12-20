"""Test upstream file checksums, library pins, environment filtering and `stack_key`."""

import os
import re

from progen2_opt import modes, stack, stock_cli


def test_pins_match_stock_bytes(tree):
    p = stack.pins()
    assert p["upstream"]["progen"]["commit"] == "c27a419c234a0997923761e1fe7daffcebf0eaf5"
    sd = os.path.join(tree, "stock", "src", "progen2")
    files = stack.stock_file_pins(p)
    for rel in files:
        assert os.path.isfile(os.path.join(sd, rel)), rel
    assert set(stack.STOCK_FILES) <= set(files)
    ok, detail, why = stack.pins_gate(p)
    assert detail["files"] and all(v == "ok" for v in detail["files"].values()), detail["files"]
    assert ok, why


def test_pinned_stack_pins():
    st = stack.stack_pins(stack.pins())
    assert (
        st["torch"] == "2.8.0"
        and st["transformers"] == "4.57.6"
        and st["tokenizers"] == "0.22.2"
        and str(st["python"]).startswith("3.12")
    )


def test_every_lock_line_carries_its_wheels_sha256(tree):
    with open(os.path.join(tree, "environment", "requirements.lock")) as f:
        lines = [line for line in f if line.strip() and not line.startswith("#")]
    hashed = re.compile(r"(\S+)==\S+ --hash=sha256:([0-9a-f]{64})\n")
    assert [line for line in lines if not hashed.fullmatch(line)] == []
    sums = dict(hashed.fullmatch(line).groups() for line in lines)
    p = stack.pins()
    assert (sums["torch"], sums["triton"]) == (
        p["pinned_stack"]["torch_wheel_sha256"],
        p["pinned_stack"]["triton_wheel_sha256"],
    )
    assert (sums["transformers"], sums["tokenizers"]) == (
        p["transformers_wheel"]["sha256"],
        p["tokenizers_wheel"]["sha256"],
    )


def test_weights_pinned_for_every_variant():
    p = stack.pins()
    for v in modes.VARIANTS:
        up = modes.UPSTREAM_NAME[v]
        assert len(stack.weight_pins(p, up)["pytorch_model.bin"]) == 64, up


def test_env_absent_spec_is_the_kit_side_names_only():
    spec = stock_cli.env_absent_spec(stack.pins())
    for name in ("PROGEN2_EXAMPLE", "PROGEN2_ANYTHING"):
        assert stock_cli._forbidden({name: "1"}, spec) == [name], name
    for name in ("CUBLAS_WORKSPACE_CONFIG", "CUDA_VISIBLE_DEVICES", "ATEN_CPU_CAPABILITY"):
        assert stock_cli._forbidden({name: "1"}, spec) == [], name
    assert stock_cli._forbidden({"PROGEN2_STOCK_DIR": "x"}, spec) == ["PROGEN2_STOCK_DIR"]
    allowed = stock_cli.env_allowed(stack.pins(), stack.DATA_ENV)
    assert {"PROGEN2_STOCK_DIR", "PROGEN2_WEIGHTS", "PROGEN2_RUN_DIR", "PROGEN2_PYTHON"} <= set(allowed)
    env = stock_cli.clean_env(
        {
            "PROGEN2_EXAMPLE": "1",
            "PROGEN2_STOCK_DIR": "/s",
            "PROGEN2_WEIGHTS": "/w",
            "PATH": "/bin",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        },
        spec,
        allowed,
    )
    assert env == {
        "PROGEN2_STOCK_DIR": "/s",
        "PROGEN2_WEIGHTS": "/w",
        "PATH": "/bin",
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    assert stock_cli.CLEAN_RECORD == {"stripped": ["PROGEN2_EXAMPLE"], "kept": ["PROGEN2_STOCK_DIR", "PROGEN2_WEIGHTS"]}
    assert (
        stock_cli.env_proof(spec, environ={"PROGEN2_PYTHON": "/o"}, modules={}, path=[], allowed=allowed)[
            "forbidden_present"
        ]
        == []
    )
    import inspect

    assert (
        "det" not in inspect.signature(stock_cli.clean_env).parameters
        and "det_level" not in inspect.signature(stock_cli.env_absent_spec).parameters
    )


def test_stack_key_of_the_pinned_stack(monkeypatch):
    # PyPI torch: CUDA version from runtime wheel.
    monkeypatch.setattr(stack, "_dist_version", {"torch": "2.8.0", "nvidia-cuda-runtime-cu12": "12.8.90"}.get)
    assert stack.stack_key({"cc": "9.0"}) == "torch2.8.0-cu128-sm90"
    # Torch from the PyTorch index: CUDA version from the local version tag.
    monkeypatch.setattr(stack, "_dist_version", {"torch": "2.8.0+cu128"}.get)
    assert stack.stack_key({"cc": "9.0"}) == "torch2.8.0-cu128-sm90"


def test_stack_key_no_gpu_is_named_not_bare_unknown():
    key = stack.stack_key({"cc": None})
    assert key.endswith("-smunknown:no_gpu") and "smunknown:no_gpu" in key and "smunknown-" not in key


def test_stack_key_no_torch_is_named_not_bare_unknown(monkeypatch):
    monkeypatch.setattr(stack, "_dist_version", lambda name: None)
    key = stack.stack_key({"cc": "9.0"})
    assert key == "torchunknown:no_torch-cuunknown:no_torch-sm90"
    assert "unknown-" not in key.split("-sm")[0].replace("unknown:no_torch", "")


def test_stack_key_no_cuda_suffix_is_named_not_bare_unknown(monkeypatch):
    monkeypatch.setattr(stack, "_dist_version", {"torch": "2.8.0+cpu", "nvidia-cuda-runtime-cu12": "12.8.90"}.get)
    key = stack.stack_key({"cc": "9.0"})
    assert key == "torch2.8.0-cuunknown:no_cuda_suffix-sm90"
