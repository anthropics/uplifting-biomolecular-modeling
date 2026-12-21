"""Test classifying RF3 source trees as upstream or patched by file hash."""

import os

import pytest

from .. import stack, tree
from . import _stubs


@pytest.fixture
def lists():
    return stack.tree_digests()


def test_the_digests_are_the_checkouts_own_files(lists):
    kit, src = stack.kit_home(), stack.stock_src()
    assert set(lists.patched) == set(tree.RF3_FILES) and len(lists.patched) == 5
    assert lists.patched == {rel: tree.sha256_file(os.path.join(kit, "patched", rel)) for rel in tree.RF3_FILES}
    assert set(lists.stock) == set(tree.RF3_FILES[1:])  # graph_flags.py does not exist upstream.
    assert lists.stock == {
        rel: tree.sha256_file(os.path.join(src, "models", "rf3", "src", rel)) for rel in tree.RF3_FILES[1:]
    }
    assert all(lists.stock[rel] != lists.patched[rel] for rel in lists.stock)
    assert all(os.path.isfile(p) for p in lists.sources.values())
    with pytest.raises(FileNotFoundError, match="Reference file not found in this checkout"):
        tree.digests(kit, str(os.path.dirname(src)))


def test_classify_names_every_state(tmp_path, lists):
    ts = tree.classify(_stubs.make_tree(str(tmp_path / "stock"), "stock"), lists)
    assert ts.state == "stock" and ts.rf3_count == "stock(5/5)" and ts.files["rf3/graph_flags.py"] == "absent"
    assert ts.line() == f"tree=stock(5/5) site-packages={ts.site_packages}"
    ts = tree.classify(_stubs.make_tree(str(tmp_path / "patched"), "patched"), lists)
    assert ts.state == "patched" and ts.rf3_count == "patched(5/5)"
    ts = tree.classify(_stubs.make_tree(str(tmp_path / "unknown"), "unknown"), lists)
    assert ts.state == "unknown" and ts.unknown == ["rf3/loss/loss.py"]
    with pytest.raises(RuntimeError, match="unexpected state of the installed rf3 files in .*: got 'unknown'"):
        tree.expect(ts, "stock", "patched")
    root = _stubs.make_tree(str(tmp_path / "mixed"), "patched")
    os.remove(os.path.join(root, "rf3", "graph_flags.py"))
    assert tree.classify(root, lists).state == "unknown"
    os.makedirs(tmp_path / "empty")
    assert tree.classify(str(tmp_path / "empty"), lists).state == "unknown"
    r = _stubs.make_tree(str(tmp_path / "stray"), "stock")
    open(os.path.join(r, "rf3", "graph_flags.py"), "w").write("# stray\n")
    t3 = tree.classify(r, lists)
    assert t3.state == "unknown" and t3.unknown == ["rf3/graph_flags.py"]
    assert tree.STATES == ("stock", "patched")


def test_locate_of_names_each_package_where_it_lives(tmp_path, lists):
    root = _stubs.make_tree(str(tmp_path / "models_src"), "stock")
    other = str(tmp_path / "src")
    os.makedirs(other)
    os.rename(os.path.join(root, "foundry"), os.path.join(other, "foundry"))
    assert tree.classify(root, lists).state == "stock"  # Foundry's location does not affect the state.
    py = _stubs.make_interpreter(str(tmp_path / "bin"), os.pathsep.join([root, other]))
    assert os.path.realpath(tree.locate_of(py)) == os.path.realpath(root) and os.path.realpath(
        tree.locate_of(py, "foundry")
    ) == os.path.realpath(other)
    assert tree.state_of(py, lists).state == "stock"
    py2 = _stubs.make_interpreter(str(tmp_path / "bin2"), root, isolated=True)
    with pytest.raises(RuntimeError, match="foundry package is not installed"):
        tree.locate_of(py2, "foundry")


def test_state_of_second_interpreter(tmp_path, lists):
    root = _stubs.make_tree(str(tmp_path / "sp"), "stock")
    py = _stubs.make_interpreter(str(tmp_path / "bin"), root)
    ts = tree.state_of(py, lists)
    assert ts.state == "stock" and os.path.realpath(ts.site_packages) == os.path.realpath(root)


def test_state_of_this_interpreter():
    import importlib.util

    if importlib.util.find_spec("rf3") is None:
        with pytest.raises(RuntimeError, match="rf3 package is not installed"):
            tree.this_site_packages()
    else:
        assert os.path.isdir(os.path.join(tree.this_site_packages(), "rf3"))
