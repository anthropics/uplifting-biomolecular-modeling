"""Check that pins, registry sources and hook finder classes match the repository."""

import os


from openfold3_ob0_opt import _autoload, cli, env, modes, registry, stack
from openfold3_ob0_opt.tests import _stubs

HOME = _stubs.tree_home()
FINDER_CLASS = {
    "fast_inference": "_LeverFinder",
    "trunk_kernels": "_Finder",
    "offload": "_PostImportFinder",
    "confhead": "_PostImportFinder",
    "tp_rowpair": "_TPFinder",
    "cells": "_PostImportFinder",
}
FINDER_OF_KIT = {k: FINDER_CLASS[k] for k in list(modes.KITS) + list(modes.PACKAGE_HOOKS)}


def test_hook_files_define_the_finder_classes():
    present = [kit for kit in FINDER_OF_KIT if os.path.isfile(os.path.join(modes.hook_dir(HOME, kit), modes.HOOK_FILE))]
    assert present == list(FINDER_OF_KIT), [k for k in FINDER_OF_KIT if k not in present]
    for kit in present:
        src = open(os.path.join(modes.hook_dir(HOME, kit), modes.HOOK_FILE), encoding="utf-8").read()
        cls = FINDER_OF_KIT[kit]
        assert f"class {cls}" in src, kit


def test_stock_pins_name_the_one_stock_configuration():
    import yaml

    p = env.pins(HOME)
    assert p["stock_config"]["file"] == modes.STOCK_YAML.replace(os.sep, "/") and p["stock_config"][
        "det_file"
    ] == modes.STOCK_DET_YAML.replace(os.sep, "/")
    assert p["stock_config"]["kernels_off_file"] == modes.KERNELS_OFF_YAML.replace(os.sep, "/") and p["stock_config"][
        "shipped_file"
    ] == modes.SHIPPED_YAML.replace(os.sep, "/")
    stock = yaml.safe_load(open(os.path.join(HOME, modes.STOCK_YAML)))
    ev = stock["model_update"]["custom"]["settings"]["memory"]["eval"]
    assert p["stock_config"]["sets"]["model_update.custom.settings.memory.eval"] == ev
    assert (
        p["stock_config"]["sets"]["pl_trainer_args.precision"] == stock["pl_trainer_args"]["precision"] == "bf16-mixed"
    )
    assert set(cli.yaml_kernels_on(os.path.join(HOME, modes.STOCK_YAML))) == {
        "use_triton_triangle_kernels",
        "use_cueq_triangle_kernels",
    }
    assert modes.STOCK_DET_YAML == modes.STOCK_YAML
    assert cli.yaml_kernels_on(os.path.join(HOME, modes.KERNELS_OFF_YAML)) == ()
    assert yaml.safe_load(open(os.path.join(HOME, modes.KERNELS_OFF_YAML)))["pl_trainer_args"] == {
        "precision": "32-true"
    }
    assert p["openfold3_version"] == _stubs.PIN and len(p["upstream"]["commit"]) >= 40
    se = p["stock_environment"]
    assert any(_autoload.ENV.startswith(x) for x in se["must_be_absent_prefixes"])
    third_party = []
    for lv in registry.LEVERS.values():
        for k in lv.env_keys:
            if not (k.startswith(modes.SWITCH_PREFIXES) or k.startswith(_autoload.ENV)):
                third_party.append((lv.name, k))
                continue
            assert any(k.startswith(x) for x in se["must_be_absent_prefixes"]), (lv.name, k)
    assert all(k == "PYTORCH_CUDA_ALLOC_CONF" for _, k in third_party), third_party
    assert not [k for k in se.get("upstream_reads", {}) if k in env.must_be_absent(HOME)]
    assert {"OPENFOLD3_OB0_CKPT", "OPENFOLD_CACHE"} <= set(se["reads"])
    assert isinstance(p["pinned_stack"]["tested_on"], str)
    assert (
        p["wheel"]["pypi"] == "openfold3==" + p["openfold3_version"]
        and len(p["wheel"]["sha256"]) == 64
        and p["wheel"]["bytes"] > 0
    )
    assert stack.pinned_weights(HOME) == (p["weights"]["file"], p["weights"]["sha256"])


def test_registry_sources_exist():
    checked = 0
    for name, lv in registry.LEVERS.items():
        assert lv.kit in modes.KITS or lv.kit in modes.PACKAGE_HOOKS or lv.kit == stack.PACKAGE, name
        for ref in lv.source.split(";"):
            path = ref.strip().split(":")[0].split(" ")[0]
            if path.split("/")[0] in modes.KITS:
                path = os.path.join(modes.KITS[path.split("/")[0]], *path.split("/")[1:])
            elif lv.kit in modes.PACKAGE_HOOKS or lv.kit == stack.PACKAGE:
                assert path.startswith("opt/openfold3_ob0_opt/"), (name, ref)
            else:
                path = os.path.join(modes.KITS[lv.kit], path)
            assert os.path.isfile(os.path.join(HOME, path)), (name, ref)
            checked += 1
    assert checked > 0


def test_check_weights_refuses_other_bytes(tmp_path):
    """Check that `check_weights` rejects a wrong or missing checkpoint."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("check_pins", os.path.join(HOME, "stock", "check_pins.py"))
    cp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cp)
    pins = env.pins(HOME)
    bad_ckpt = tmp_path / "not_the_weights.pt"
    bad_ckpt.write_bytes(b"not the pinned checkpoint bytes")
    bad, detail = cp.check_weights(pins, str(bad_ckpt))
    assert bad and " have sha256 " in bad[0] and detail["is_pinned"] is False
    missing = tmp_path / "absent.pt"
    bad, detail = cp.check_weights(pins, str(missing))
    assert bad and "no such file" in bad[0] and detail["exists"] is False


def test_registry_markers_are_printed_by_the_kits():
    checked = 0
    for name, lv in registry.LEVERS.items():
        if not lv.marker:
            continue
        roots = (
            [os.path.join(HOME, modes.KITS[lv.kit])]
            if lv.kit in modes.KITS
            else [os.path.join(HOME, "opt", "openfold3_ob0_opt", n + ".py") for n in stack.ACTIVATION_MODULES]
            if lv.kit == stack.PACKAGE
            else [
                modes.hook_dir(HOME, lv.kit),
                os.path.join(HOME, "opt", "openfold3_ob0_opt", lv.kit + ".py"),
                os.path.join(HOME, "opt", "openfold3_ob0_opt", lv.kit),
            ]
        )
        roots = [r for r in roots if os.path.exists(r)]
        assert roots, (name, lv.kit)
        text = ""
        for top in roots:
            walk = [(os.path.dirname(top), [], [os.path.basename(top)])] if os.path.isfile(top) else os.walk(top)
            for root, _, files in walk:
                for f in files:
                    if f.endswith(".py"):
                        text += open(os.path.join(root, f), encoding="utf-8", errors="replace").read()
        head = lv.marker.split(" ")[0]
        assert head in text, (name, lv.marker)
        checked += 1
    assert checked > 0
