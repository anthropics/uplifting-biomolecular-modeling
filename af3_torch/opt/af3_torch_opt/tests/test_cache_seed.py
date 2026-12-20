"""Tests for seeding a cold cache root from prebuilt caches."""

import json
import os
import re
import tempfile

import pytest

from af3_torch_opt import cli, stack

CACHE_RE = re.compile(
    r"^\[af3-torch-opt\] CACHE cache_seed=(seeded:\S+ files=\d+ mb=[\d.]+ seconds=[\d.]+ groups_rewritten=\d+ children_ok=\d+/\d+( groups_dropped=\d+:\S+)? from=\S+|kept files=\d+|none:\S+) root=\S+$"
)


def _tree(root, files):
    for rel, data in files.items():
        p = os.path.join(root, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(data)


def _venv(tmp_path, monkeypatch):
    prefix = tmp_path / "torch_venv"
    (prefix / "bin").mkdir(parents=True)
    (prefix / "bin" / "python").write_text("#!/bin/sh\n")
    monkeypatch.setenv("AF3_TORCH_PY", str(prefix / "bin" / "python"))
    return str(prefix), os.path.join(str(prefix), "share", "af3_torch_cache")


def test_key_is_from_the_pins():
    P = stack.pins()
    torch_v = str(P["check_packages"]["torch_python"]["torch"]).split("+")[0]
    cuda = str(P["cuda"]).replace(".", "")
    assert stack.cache_seed_key("90") == stack.cache_seed_key("9.0") == f"torch{torch_v}-cu{cuda}-sm90"
    assert re.match(r"^torch\d+\.\d+\.\d+-cu\d+-sm80$", stack.cache_seed_key("8.0"))


def test_seed_home_is_under_the_interpreters_prefix_not_its_realpath(tmp_path, monkeypatch):
    prefix, home_ = _venv(tmp_path, monkeypatch)
    real = tmp_path / "base" / "bin"
    real.mkdir(parents=True)
    (real / "python3.12").write_text("#!/bin/sh\n")
    os.remove(os.path.join(prefix, "bin", "python"))
    os.symlink(str(real / "python3.12"), os.path.join(prefix, "bin", "python"))
    assert stack.cache_seed_home() == home_ == os.path.join(prefix, "share", "af3_torch_cache")
    monkeypatch.delenv("AF3_TORCH_PY")
    assert stack.cache_seed_home() is None


def test_a_cold_root_is_seeded_leaf_for_leaf_and_the_line_says_so(tmp_path, monkeypatch):
    _prefix, home_ = _venv(tmp_path, monkeypatch)
    key = stack.cache_seed_key("90")
    _tree(
        os.path.join(home_, key),
        {
            "triton/ab12/kernel.cubin": b"\x00" * 1000,
            "triton/ab12/__grp__kernel.json": b"{}",
            "inductor/fx/cd34/entry": b"x" * 500,
        },
    )
    _tree(os.path.join(home_, stack.cache_seed_key("80")), {"triton/zz99/other.cubin": b"\x01"})
    root = str(tmp_path / "cache")
    _tree(root, {"weights_digests.json": b"{}"})  # A root containing only `weights_digests.json` still gets seeded.
    rec = stack.seed_cache_root(root, cc="90")
    assert (
        rec["state"] == "seeded"
        and rec["key"] == key
        and rec["files"] == 3
        and rec["mb"] == round(1502 / 1e6, 1)
        and rec["src"] == os.path.join(home_, key)
    )
    assert sorted(os.path.relpath(os.path.join(dp, f), root) for dp, _, fs in os.walk(root) for f in fs) == [
        "inductor/fx/cd34/entry",
        "triton/ab12/__grp__kernel.json",
        "triton/ab12/kernel.cubin",
        "weights_digests.json",
    ]
    with open(os.path.join(root, "triton/ab12/kernel.cubin"), "rb") as f:
        assert f.read() == b"\x00" * 1000
    ln = stack.cache_seed_line(rec)
    assert (
        CACHE_RE.match(ln)
        and ln.startswith(f"[af3-torch-opt] CACHE cache_seed=seeded:{key} files=3 mb=0.0 seconds=")
        and ln.endswith(f" from={os.path.join(home_, key)} root={root}")
    )
    again = stack.seed_cache_root(root, cc="90")
    assert (
        again["state"] == "kept"
        and again["files"] == 3
        and stack.cache_seed_line(again) == f"[af3-torch-opt] CACHE cache_seed=kept files=3 root={root}"
    )


def test_a_root_holding_kernels_is_kept_as_it_is(tmp_path, monkeypatch):
    _prefix, home_ = _venv(tmp_path, monkeypatch)
    _tree(os.path.join(home_, stack.cache_seed_key("90")), {"triton/ab12/kernel.cubin": b"seed"})
    root = str(tmp_path / "cache")
    _tree(root, {"inductor/own/entry": b"mine"})
    rec = stack.seed_cache_root(root, cc="90")
    assert rec["state"] == "kept" and rec["files"] == 1 and not os.path.exists(os.path.join(root, "triton"))


def test_none_by_name_no_tree_for_this_card_no_seed_dir_no_capability_unwritable_root(tmp_path, monkeypatch):
    _prefix, home_ = _venv(tmp_path, monkeypatch)
    root = str(tmp_path / "cache")
    assert stack.seed_cache_root(root, cc="90")["reason"] == "no_seed_dir"
    _tree(os.path.join(home_, stack.cache_seed_key("80")), {"triton/x/y": b"1"})
    rec = stack.seed_cache_root(root, cc="90")
    assert (rec["state"], rec["reason"]) == ("none", f"key_absent:{stack.cache_seed_key('90')}") and not os.path.exists(
        root
    )
    assert (
        stack.cache_seed_line(rec)
        == f"[af3-torch-opt] CACHE cache_seed=none:key_absent:{stack.cache_seed_key('90')} root={root}"
    )
    monkeypatch.setattr(stack, "device_cc", lambda environ=None: None)
    assert stack.seed_cache_root(root)["reason"] == "cc_unknown"
    blocker = tmp_path / "file"
    blocker.write_text("x")
    rec = stack.seed_cache_root(str(blocker / "cache"), cc="80")
    assert rec["state"] == "none" and rec["reason"].startswith("unwritable:")
    monkeypatch.delenv("AF3_TORCH_PY")
    assert stack.seed_cache_root(root, cc="90")["reason"] == "no_seed_dir"


def test_device_cc_falls_back_to_the_gpu_class_word_without_nvidia_smi(monkeypatch):
    import shutil

    monkeypatch.setattr(shutil, "which", lambda name: None)
    monkeypatch.setenv("AF3_TORCH_GPU", "A100")
    assert stack.device_cc() == "80"
    monkeypatch.setenv("AF3_TORCH_GPU", "H100")
    assert stack.device_cc() == "90"
    monkeypatch.setenv("AF3_TORCH_GPU", "a100_80gb")
    assert stack.device_cc() == "80"
    monkeypatch.delenv("AF3_TORCH_GPU")
    assert stack.device_cc() is None


def test_pred_and_warm_print_one_cache_line_before_any_model_process(box, capsys, monkeypatch):
    monkeypatch.setattr(stack, "device_cc", lambda environ=None: "90")
    home_ = stack.cache_seed_home()
    assert home_ == str(box["tmp"] / "share" / "af3_torch_cache")
    key = stack.cache_seed_key("90")
    _tree(os.path.join(home_, key), {"triton/ab12/kernel.cubin": b"\x00" * 10, "inductor/fx/cd34/entry": b"x"})
    (box["tmp"] / "t").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(box["tmp"] / "t"))
    assert cli.main(["warm", "--mode", "off"]) == 0
    err = capsys.readouterr().err
    cache = [ln for ln in err.splitlines() if ln.startswith("[af3-torch-opt] CACHE ")]
    assert (
        len(cache) == 2
        and cache[0].startswith(f"[af3-torch-opt] CACHE cache_seed=seeded:{key} files=2 ")
        and cache[1] == f"[af3-torch-opt] CACHE cache_seed=kept files=2 root={stack.cache_root()}"
    ), err
    assert (
        err.index(cache[0])
        < err.index("[af3-torch-opt] ACTIVE ")
        < err.index(cache[1])
        < err.index("[af3-torch-opt] COMMAND ")
        < err.index("[af3-torch-opt] WARM ")
    )
    warm = [ln for ln in err.splitlines() if ln.startswith("[af3-torch-opt] WARM ")][0]
    assert (
        re.search(r" cache_before=(\d+)files/", warm)
        and int(re.search(r" cache_before=(\d+)files/", warm).group(1)) >= 2
    )
    assert os.path.isfile(os.path.join(stack.cache_root(), "triton", "ab12", "kernel.cubin"))


OLD_ROOT = "/old/cache"


def _group(members):
    return json.dumps({"child_paths": members}).encode()


def _prebuilt_tree(home_, key):
    t = os.path.join(home_, key)
    files = {}
    for kdir, name in (("triton/AB12", "_glu_kernel"), ("triton/CD34", "triton_poi_fused_0")):
        for ext in ("cubin", "json", "ttir", "ptx"):
            files[f"{kdir}/{name}.{ext}"] = f"{name}.{ext}".encode()
        files[f"{kdir}/__grp__{name}.json"] = _group(
            {f"{name}.{ext}": f"{OLD_ROOT}/{kdir}/{name}.{ext}" for ext in ("cubin", "json", "ttir", "ptx")}
        )
    files["inductor/triton/0/EF56/triton_red_1.cubin"] = b"r"
    files["inductor/triton/0/EF56/triton_red_1.json"] = b"{}"
    files["inductor/triton/0/EF56/__grp__triton_red_1.json"] = _group(
        {
            "triton_red_1.cubin": f"{OLD_ROOT}/inductor/triton/0/EF56/triton_red_1.cubin",
            "triton_red_1.json": f"{OLD_ROOT}/inductor/triton/0/EF56/triton_red_1.json",
        }
    )
    files["triton/GH78/sub/deep.cubin"] = b"d"  # Child file in a subdirectory of its manifest, matched by path suffix.
    files["triton/GH78/__grp__deep.json"] = _group({"deep.cubin": f"/some/other/prefix/triton/GH78/sub/deep.cubin"})
    files["triton/IJ90/_glu_kernel.autotune.json"] = b"{}"
    files["inductor/fxgraph/aa/key"] = b"pickled"
    _tree(t, files)
    return t


def _replica_get_group(manifest_path):
    """Return existing child paths, like triton 3.7.1 runtime/cache.py FileCacheManager.get_group."""
    with open(manifest_path) as f:
        cps = json.load(f).get("child_paths")
    return {c: q for c, q in cps.items() if os.path.exists(q)}


def test_seeded_group_manifests_name_the_copies_and_triton_reads_full_groups(tmp_path, monkeypatch):
    _prefix, home_ = _venv(tmp_path, monkeypatch)
    key = stack.cache_seed_key("90")
    _prebuilt_tree(home_, key)
    root = str(tmp_path / "elsewhere" / "cache")
    rec = stack.seed_cache_root(root, cc="90")
    assert rec["state"] == "seeded" and rec["files"] == 17
    assert (
        rec["groups_rewritten"],
        rec["children_ok"],
        rec["children"],
        rec["groups_dropped"],
        rec["first_dropped"],
    ) == (4, 11, 11, 0, None)
    manifests = [os.path.join(dp, f) for dp, _, fs in os.walk(root) for f in fs if f.startswith("__grp__")]
    assert len(manifests) == 4
    for m in manifests:
        cps = json.load(open(m))["child_paths"]
        assert cps and all(q.startswith(root + os.sep) and os.path.isfile(q) for q in cps.values()), (m, cps)
        assert _replica_get_group(m) == cps
        assert not os.path.exists(m + ".seedtmp")
    deep = json.load(open(os.path.join(root, "triton/GH78/__grp__deep.json")))["child_paths"]
    assert deep == {"deep.cubin": os.path.join(root, "triton/GH78/sub/deep.cubin")}
    ln = stack.cache_seed_line(rec)
    assert CACHE_RE.match(ln) and " groups_rewritten=4 children_ok=11/11 from=" in ln and "groups_dropped" not in ln, ln
    try:
        from triton.runtime.cache import FileCacheManager
    except Exception:
        return
    monkeypatch.setenv("TRITON_CACHE_DIR", os.path.join(root, "triton"))
    grp = FileCacheManager("AB12").get_group("_glu_kernel.json")
    assert grp == {
        f"_glu_kernel.{e}": os.path.join(root, "triton/AB12", f"_glu_kernel.{e}")
        for e in ("cubin", "json", "ttir", "ptx")
    }, grp
    monkeypatch.setenv("TRITON_CACHE_DIR", os.path.join(root, "inductor/triton/0"))
    assert FileCacheManager("EF56").get_group("triton_red_1.json") == {
        f"triton_red_1.{e}": os.path.join(root, "inductor/triton/0/EF56", f"triton_red_1.{e}")
        for e in ("cubin", "json")
    }


def test_a_manifest_with_a_lost_member_is_named_once_and_never_fatal(tmp_path, monkeypatch):
    _prefix, home_ = _venv(tmp_path, monkeypatch)
    key = stack.cache_seed_key("80")
    t = _prebuilt_tree(home_, key)
    os.remove(os.path.join(t, "triton/CD34/triton_poi_fused_0.ptx"))
    _tree(t, {"triton/ZZ00/__grp__corrupt.json": b"{not json"})
    root = str(tmp_path / "r80")
    rec = stack.seed_cache_root(root, cc="80")
    assert rec["state"] == "seeded"
    assert (rec["groups_rewritten"], rec["children_ok"], rec["children"], rec["groups_dropped"]) == (3, 10, 11, 2)
    assert rec["first_dropped"] in ("triton/CD34/__grp__triton_poi_fused_0.json", "triton/ZZ00/__grp__corrupt.json")
    kept = json.load(open(os.path.join(root, "triton/CD34/__grp__triton_poi_fused_0.json")))["child_paths"]
    assert kept["triton_poi_fused_0.ptx"] == f"{OLD_ROOT}/triton/CD34/triton_poi_fused_0.ptx"
    assert kept["triton_poi_fused_0.cubin"] == os.path.join(root, "triton/CD34/triton_poi_fused_0.cubin")
    ln = stack.cache_seed_line(rec)
    assert (
        CACHE_RE.match(ln)
        and f" groups_rewritten=3 children_ok=10/11 groups_dropped=2:{rec['first_dropped']} from=" in ln
    ), ln


def test_reroot_by_tail_takes_the_last_cache_segment_whatever_the_prefix():
    assert stack._reroot_by_tail("/tmp/old_root/triton/AB/x.cubin", "/r") == "/r/triton/AB/x.cubin"
    assert stack._reroot_by_tail("/some/prefix/inductor/triton/0/EF/y.json", "/r") == "/r/triton/0/EF/y.json"
    assert stack._reroot_by_tail("/no/segment/here/x.cubin", "/r") is None


def test_model_processes_get_the_verdict_dir_under_the_cache_root_unless_the_caller_set_it(tmp_path, monkeypatch):
    monkeypatch.setenv("AF3_TORCH_CACHE_ROOT", str(tmp_path / "root"))
    assert stack.cache_dirs()["OPT_CORE_VERDICT_DIR"] == str(tmp_path / "root" / "verdict")
    monkeypatch.delenv("OPT_CORE_VERDICT_DIR", raising=False)
    env = stack.model_process_env(jax=True)
    assert env["OPT_CORE_VERDICT_DIR"] == str(tmp_path / "root" / "verdict") and env["TRITON_CACHE_DIR"] == str(
        tmp_path / "root" / "triton"
    )
    for theirs in ("0", str(tmp_path / "mine")):
        monkeypatch.setenv("OPT_CORE_VERDICT_DIR", theirs)
        assert stack.model_process_env(jax=True)["OPT_CORE_VERDICT_DIR"] == theirs
        assert (
            stack.model_process_env({"OPT_CORE_VERDICT_DIR": theirs, "PATH": "/bin"}, jax=True)["OPT_CORE_VERDICT_DIR"]
            == theirs
        )


def test_the_seed_carries_the_verdict_leaf(tmp_path, monkeypatch):
    _prefix, home_ = _venv(tmp_path, monkeypatch)
    key = stack.cache_seed_key("90")
    _tree(
        os.path.join(home_, key),
        {
            "triton/ab12/kernel.cubin": b"\x00",
            "verdict/trimul_native/gate-0123456789abcdef01234567.json": b'{"schema": 1}',
        },
    )
    root = str(tmp_path / "root")
    rec = stack.seed_cache_root(root, cc="90")
    assert rec["state"] == "seeded" and rec["files"] == 2
    assert os.path.isfile(os.path.join(root, "verdict", "trimul_native", "gate-0123456789abcdef01234567.json"))
    assert stack.seed_cache_root(root, cc="90")["state"] == "kept"
