"""Tests for the `stack` module, including GPU checks and kernel cache lookup."""

import os

from e1_opt import stack, stock_score
from e1_opt.tests import _stubs


def test_card_names_are_the_kits_own_pin_table_names():
    pins = _stubs.pins_or_skip()
    assert set(stack.CARDS) <= set(pins.TRITON_AUTOTUNE_PIN), (
        "the card gate's names must be spelled as the kit's pin table spells them"
    )
    assert {cls for cls, _ in stack.CARDS.values()} == {"h100", "h200", "a100"}
    assert set(stack.CARD_CAPABILITY.values()) == {cls for cls, _ in stack.CARDS.values()}
    for name, (cls, _) in stack.CARDS.items():
        assert pins.gpu_class_key(name) == cls
    for name in (
        "NVIDIA A100-SXM4-80GB",
        "NVIDIA A100 80GB PCIe",
        "NVIDIA A100-SXM4-40GB",
        "NVIDIA A100-PCIE-40GB",
        "A100-80GB",
        "A100-40GB",
    ):
        assert pins.gpu_class_key(name) == "a100", name
    for name, cls in (
        ("NVIDIA H100 80GB HBM3", "h100"),
        ("NVIDIA H100 NVL", "h100"),
        ("NVIDIA H200", "h200"),
        ("NVIDIA H100 PCIe", "nvidia h100 pcie"),
    ):
        assert pins.gpu_class_key(name) == cls, name


def test_card_class_and_notes(monkeypatch):
    """Check that the GPU check adds notes and fails only when no GPU is visible."""
    monkeypatch.delenv(stack.ENV_TARGET_GPU, raising=False)
    name, (cls, mib) = next(iter(stack.CARDS.items()))
    OK = lambda c: {"ok": True, "class": c, "notes": [], "reason": None}
    assert stack.card_gate({"name": name, "mib": mib}) == OK(cls)
    r = stack.card_gate({"name": name, "mib": mib - int(0.03 * mib)})
    assert (
        r["ok"]
        and r["class"] == cls
        and len(r["notes"]) == 1
        and f"reports {mib - int(0.03 * mib)} MiB, but type {cls} normally has {mib} MiB" in r["notes"][0]
    )
    r = stack.card_gate({"name": "NVIDIA H100 NVL", "mib": 97871, "cc": "9.0"})
    assert (
        r["ok"]
        and r["class"] is None
        and r["notes"][0].startswith(
            "GPU 'NVIDIA H100 NVL' (compute capability 9.0, 97871 MiB) is not one of the tested types (a100|h100|h200)"
        )
    )
    r = stack.card_gate({"name": "NVIDIA H100 PCIe", "mib": mib})
    assert r["ok"] and r["class"] is None and "not one of the tested types" in r["notes"][0]
    assert stack.card_gate({"name": "NVIDIA A100 80GB PCIe", "mib": 81920, "cc": "8.0"}) == OK("a100")
    assert stack.card_gate({"name": "NVIDIA A100-SXM4-80GB", "mib": 81920, "cc": "8.0"}) == OK("a100")
    assert stack.card_gate({"name": "NVIDIA A100-SXM4-40GB", "mib": 40960, "cc": "8.0"}) == OK("a100")
    assert stack.card_gate({"name": "NVIDIA A100-PCIE-40GB", "mib": 40536, "cc": "8.0"}) == OK("a100")
    assert stack.card_gate({"name": "NVIDIA A100-SXM4-40GB", "mib": 40441, "cc": "8.0"}) == OK("a100")
    assert stack.card_gate({"name": "NVIDIA A100-SXM4-80GB", "mib": 81050, "cc": "8.0"}) == OK("a100")
    r = stack.card_gate({"name": "NVIDIA A30", "mib": 24576, "cc": "8.0"})
    assert (
        r["ok"]
        and r["class"] is None
        and "not one of the tested types" in r["notes"][0]
        and "compute capability 8.0, 24576 MiB" in r["notes"][0]
    )
    r = stack.card_gate({"name": "NVIDIA A100-SXM4-80GB", "mib": 61440, "cc": "8.0"})
    assert (
        r["ok"] and r["class"] == "a100" and "reports 61440 MiB, but type a100 normally has 81920 MiB" in r["notes"][0]
    )
    g = stack.card_gate(None)
    assert not g["ok"] and g["reason"].startswith("no GPU found") and g["notes"] == []
    monkeypatch.setenv(stack.ENV_TARGET_GPU, "a100")
    assert stack.card_gate({"name": "NVIDIA A100-SXM4-40GB", "mib": 40960, "cc": "8.0"}) == OK("a100")
    assert stack.card_gate({"name": "NVIDIA A100-SXM4-80GB", "mib": 81920, "cc": "8.0"}) == OK("a100")
    monkeypatch.setenv(stack.ENV_TARGET_GPU, "h200")
    r = stack.card_gate({"name": name, "mib": mib})
    assert (
        r["ok"]
        and r["class"] == cls
        and r["notes"] == [f"using the config for h200 (MODEL_OPT_TARGET_GPU) on a GPU of type {cls}"]
    )
    monkeypatch.setenv(stack.ENV_TARGET_GPU, cls.upper())
    assert stack.card_gate({"name": name, "mib": mib}) == OK(cls)


def test_stack_key_grammar(monkeypatch):
    monkeypatch.delitem(__import__("sys").modules, "torch", raising=False)
    assert stack.stack_key({"sm": "sm90"}, {"torch": "2.8.0+cu128"}) == "torch2.8.0-cu128-sm90"
    assert stack.stack_key(None, {"torch": "2.8.0"}) == "torch2.8.0-cuNA-smNA"
    assert stack.stack_key({"sm": "sm100"}, {"torch": None}) == "torchNA-cuNA-sm100"


def test_fake_nvidia_smi_probe(monkeypatch, tmp_path):
    d = _stubs.write_fake_nvidia_smi(str(tmp_path), "NVIDIA H200", 143771, "9.0")
    monkeypatch.setenv("PATH", d + os.pathsep + os.environ.get("PATH", ""))
    g = stack.probe_gpu_nvidia_smi()
    assert g == {"name": "NVIDIA H200", "mib": 143771, "cc": "9.0", "sm": "sm90", "source": "nvidia-smi"}
    assert stack.card_gate(g)["class"] == "h200"


def test_kernel_snapshot_search_order(monkeypatch, tmp_path):
    pins = _stubs.pins_or_skip()
    caches = _stubs.write_stub_caches(str(tmp_path), pins, "300m")
    monkeypatch.setenv("KERNELS_CACHE", caches["kernels_cache"])
    monkeypatch.setenv("HF_HOME", caches["hf_home"])
    k = stack.kernel_snapshot(pins)
    # The stub file fails the SHA-256 check.
    assert k["present"] and k["root"] == caches["kernels_cache"] and k["layer_norm_py_sha256_ok"] is False
    assert stack.kernel_cache_roots()[0] == caches["kernels_cache"] and stack.kernel_cache_roots()[-1] == os.path.join(
        caches["hf_home"], "hub"
    )
    monkeypatch.delenv("KERNELS_CACHE")
    k = stack.kernel_snapshot(pins)
    assert not k["present"] and k["searched"] == [
        os.path.join(
            caches["hf_home"],
            "hub",
            "models--" + pins.KERNEL["repo"].replace("/", "--"),
            "snapshots",
            pins.KERNEL["rev"],
        )
    ]
    monkeypatch.setitem(pins.KERNEL, "layer_norm_py_sha256", caches["kernel_sha256"])
    monkeypatch.setenv("HF_KERNELS_CACHE", caches["kernels_cache"])
    assert stack.kernel_snapshot(pins)["layer_norm_py_sha256_ok"] is True


def test_must_be_absent_sets_agree_between_stack_and_the_stock_runner():
    assert stack.MUST_BE_ABSENT_PREFIXES == stock_score.MUST_BE_ABSENT_PREFIXES
    assert (
        stack.KIT_MODULE_PREFIXES == stock_score.KIT_MODULE_PREFIXES
        and stack.KIT_DIR_MARKERS == stock_score.KIT_DIR_MARKERS
    )
    import re

    pat = re.compile(r"^(E1_OPT|E1_KIT|E1_VARIANT|MODEL_OPT)")
    for p in stack.MUST_BE_ABSENT_PREFIXES:
        assert pat.match(p + "_X"), p
    assert not pat.match("HF_HOME=x") and not pat.match("TRITON_CACHE_DIR=x")


def test_paths_follow_model_opt(monkeypatch, tmp_path):
    monkeypatch.setenv(stack.ENV_HOME, str(tmp_path))
    assert stack.tree_home() == str(tmp_path) and stack.forward_root() == str(tmp_path / "opt" / "forward")
    assert stack.kit_entry().endswith(os.path.join("kits", "eager", "__init__.py"))
    monkeypatch.delenv(stack.ENV_HOME)
    assert stack.tree_home() == os.path.dirname(stack.opt_home())


def test_card_gate_memory_within_two_percent():
    from e1_opt import stack

    assert stack.CARD_MIB_TOLERANCE == 0.02
    name, (cls, want) = next(iter(stack.CARDS.items()))
    for mib in (want, want - int(0.006 * want), want - int(0.015 * want)):
        assert stack.card_gate({"name": name, "mib": mib}) == {"ok": True, "class": cls, "notes": [], "reason": None}
    g = stack.card_gate({"name": name, "mib": want - int(0.03 * want)})
    assert g["ok"] and g["class"] == cls and len(g["notes"]) == 1 and "reports" in g["notes"][0]
    g = stack.card_gate({"name": name, "mib": None})
    assert g["ok"] and g["class"] == cls and "reports None MiB" in g["notes"][0]


def test_the_kit_reads_no_environment_variable_of_its_own():
    import os, re
    from e1_opt import stack

    kits = os.path.join(stack.tree_home(), "opt", "forward", "e1_engines", "e1", "kits")
    found, getenv = set(), set()
    for d, _, fs in os.walk(kits):
        for f in fs:
            if f.endswith(".py") and "/tests" not in d:
                src = open(os.path.join(d, f), encoding="utf-8", errors="replace").read()
                found |= set(re.findall(r"\bE1_KIT[A-Z0-9_]*", src))
                getenv |= set(re.findall(r"os\.environ(?:\.get)?[\[(]\s*[\"']([A-Z0-9_]+)", src)) | set(
                    re.findall(r"os\.getenv\(\s*[\"']([A-Z0-9_]+)", src)
                )
    assert found <= {"E1_KIT"}, sorted(found)
    assert getenv <= {
        "HF_HOME", "HF_HUB_CACHE", "KERNELS_CACHE", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR",
        "CUBLAS_WORKSPACE_CONFIG", "PYTHONHASHSEED", "USE_FLASH_ATTN", "FAST_BLOCK_MASK", "MODEL_OPT_TARGET_GPU",
    }, sorted(getenv)


def test_a_prefixed_variable_the_kit_never_reads_is_not_a_refusal(monkeypatch, tmp_path, capsys):
    from e1_opt import cli, report

    box = _stubs.setup_box(monkeypatch, tmp_path)
    _stubs.patch_pins_for_stub(monkeypatch, box["pins"], box["variant"], box["caches"])
    monkeypatch.setenv("E1_KIT_OTHER", "x")
    monkeypatch.setenv("E1_OPT_KIT", "/somewhere")
    rc = cli.main(["check", "--variant", box["variant"], "--mode", "exact"])
    line = capsys.readouterr().out.splitlines()[0]
    assert rc == 0 and report.RE_DRY_RUN.match(line).group("would_refuse") == "none", line
