"""Tests for the template guard on synthetic upstream modules."""

import ast
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from openfold3_ob0_opt import templ_guard
from openfold3_ob0_opt.tests import _stubs

HERE = os.path.dirname(os.path.abspath(__file__))
STOCK = os.path.normpath(
    os.path.join(
        HERE, "..", "..", "..", "stock", "src", "openfold3", "core", "data", "primitives", "structure", "template.py"
    )
)
HOME = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
COUNTER_KEYS = ("installed", "declared", "alive", "input_dropped", "ignored", "sampled", "real", "dropped", "all_dummy")


class FakeAtomArray:
    """Minimal fake AtomArray backed by equal-length numpy columns."""

    COLS = (
        "chain_id", "res_id", "res_name", "atom_name", "molecule_type_id", "occupancy", "token_position", "token_id",
    )

    def __init__(self, **cols):
        self._cols = {k: np.asarray(v) for k, v in cols.items()}

    def __getattr__(self, k):
        if k.startswith("_"):
            raise AttributeError(k)
        return self._cols[k]

    def __getitem__(self, idx):
        return FakeAtomArray(**{k: v[idx] for k, v in self._cols.items()})

    def __len__(self):
        return len(next(iter(self._cols.values())))


def chain(res_ids, chain_id="A", res_name="ALA", atom_name="CA", token0=0):
    n = len(res_ids)
    return FakeAtomArray(
        chain_id=[chain_id] * n,
        res_id=list(res_ids),
        res_name=[res_name] * n,
        atom_name=[atom_name] * n,
        molecule_type_id=[0] * n,
        occupancy=[1.0] * n,
        token_position=list(range(token0, token0 + n)),
        token_id=list(range(token0, token0 + n)),
    )


def stock_map_function():
    """Compile upstream's map_token_pos_to_template_residues with numpy stubs for its globals."""
    src = open(
        _stubs.stock_src("openfold3", "core", "data", "primitives", "structure", "template.py"), encoding="utf-8"
    ).read()
    fn = next(
        n
        for n in ast.parse(src).body
        if isinstance(n, ast.FunctionDef) and n.name == "map_token_pos_to_template_residues"
    )
    fn.decorator_list = []
    mod = ast.Module(body=[fn], type_ignores=[])
    ns = {
        "np": np,
        "AtomArray": FakeAtomArray,
        "TemplateCacheEntry": object,
        "struc": types.SimpleNamespace(
            get_residue_starts=lambda a: np.flatnonzero(np.r_[True, a.res_id[1:] != a.res_id[:-1]])
            if len(a)
            else np.zeros(0, int)
        ),
        "get_token_starts": lambda a: np.flatnonzero(np.r_[True, a.token_id[1:] != a.token_id[:-1]])
        if len(a)
        else np.zeros(0, int),
        "MoleculeType": lambda ids: int(np.asarray(ids).ravel()[0]),
        "MOLECULE_TYPE_TO_RESIDUES_3": {0: ["ALA", "GLY", "SER"]},
        "TemplateSlice": lambda **kw: types.SimpleNamespace(**kw),
    }
    exec(compile(mod, STOCK, "exec"), ns)
    return ns["map_token_pos_to_template_residues"]


class Entry:
    def __init__(self, idx_map, name):
        self.idx_map = np.asarray(idx_map, dtype=int)
        self.template_pdb_chain_id = name
        self.index = 0
        self.release_date = "2020-01-01"


class CacheEntry:
    def __init__(self, index, release_date, idx_map):
        self.index, self.release_date, self.idx_map = index, release_date, idx_map


def stock_sample_function():
    """Compile upstream's sample_templates with stubs for its globals."""
    src = open(
        _stubs.stock_src("openfold3", "core", "data", "primitives", "structure", "template.py"), encoding="utf-8"
    ).read()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "sample_templates")
    fn.decorator_list = []
    mod = ast.Module(body=[fn], type_ignores=[])
    ns = {
        "np": np,
        "Path": Path,
        "Any": object,
        "TemplateCacheEntry": CacheEntry,
        "logger": types.SimpleNamespace(warning=lambda *a, **k: None),
    }
    exec(compile(mod, STOCK, "exec"), ns)
    return ns["sample_templates"]


def write_cache_entry(path, template_ids, n=10):
    np.savez(
        str(path),
        **{
            tid: np.array(
                {
                    "index": i,
                    "release_date": "2020-01-01",
                    "idx_map": np.asarray([[q, 100 + q] for q in range(1, n + 1)]),
                },
                dtype=object,
            )
            for i, tid in enumerate(template_ids)
        },
    )
    return Path(str(path) if str(path).endswith(".npz") else str(path) + ".npz")


def structure_array_dir(root, template_ids, fmt="npz"):
    for tid in template_ids:
        d = os.path.join(root, tid.split("_")[0])
        os.makedirs(d, exist_ok=True)
        open(os.path.join(d, f"{tid}.{fmt}"), "wb").close()
    return Path(root)


@pytest.fixture()
def stock_modules(monkeypatch):
    """Install fake upstream structure and pipeline modules, then the guard."""
    struct = types.ModuleType(templ_guard.STRUCT_MODULE)
    struct.map_token_pos_to_template_residues = stock_map_function()
    struct.sample_templates = stock_sample_function()

    def align_template_to_query(
        sampled_template_data,
        template_structures_directory,
        template_structure_array_directory,
        template_file_format,
        ccd,
        atom_array_query_chain,
    ):
        slices = []
        for name, (entry, tmpl_arr) in sampled_template_data.items():
            struct.map_token_pos_to_template_residues(slices, entry, atom_array_query_chain, tmpl_arr)
        return slices

    struct.align_template_to_query = align_template_to_query
    pipe = types.ModuleType(templ_guard.PIPELINE_MODULE)
    pipe.align_template_to_query = align_template_to_query
    pipe.sample_templates = struct.sample_templates

    def process_template_structures_of3(chains, assembly_data=None, **sample_kw):
        out = {}
        for cid, (q, sampled) in chains.items():
            if assembly_data is not None:
                got = pipe.sample_templates(
                    assembly_data=assembly_data, template_cache_directory=None, chain_id=cid, **sample_kw
                )
                sampled = {tid: (Entry(e.idx_map, tid), FULL) for tid, e in got.items()}
            out[cid] = pipe.align_template_to_query(
                sampled_template_data=sampled,
                template_structures_directory=None,
                template_structure_array_directory=None,
                template_file_format="cif",
                ccd=None,
                atom_array_query_chain=q,
            )
        return out

    pipe.process_template_structures_of3 = process_template_structures_of3
    monkeypatch.setitem(sys.modules, templ_guard.STRUCT_MODULE, struct)
    monkeypatch.setitem(sys.modules, templ_guard.PIPELINE_MODULE, pipe)
    for k in COUNTER_KEYS:
        monkeypatch.setitem(templ_guard.CENSUS, k, 0 if k != "installed" else False)
    monkeypatch.setitem(templ_guard.CENSUS, "events", [])
    monkeypatch.setattr(templ_guard, "DECLARED", {})
    templ_guard.install()
    yield struct, pipe
    if templ_guard.FINDER in sys.meta_path:
        sys.meta_path.remove(templ_guard.FINDER)


QUERY = chain(range(1, 11))
IDX = [[q, 100 + q] for q in range(1, 11)]
FULL = chain(range(101, 111), chain_id="T")
PARTIAL = chain(range(101, 107), chain_id="T")  # Residues 107..110 are unresolved in the template structure.


def test_stock_drops_silently_and_the_guard_names_it(stock_modules, capsys):
    struct, _ = stock_modules
    slices = []
    struct.map_token_pos_to_template_residues(slices, Entry(IDX, "2abc_B"), QUERY, PARTIAL)
    assert slices == []
    err = capsys.readouterr().err
    assert (
        "[openfold3_ob0-opt] TEMPLATE DROPPED chain=A template=2abc_B reason=unresolved_aligned_residues=4/10" in err
    ), err
    assert (
        templ_guard.CENSUS["dropped"] == 1
        and templ_guard.CENSUS["events"][0]["reason"] == "unresolved_aligned_residues=4/10"
    )
    struct.map_token_pos_to_template_residues(slices, Entry(IDX, "1abc_A"), QUERY, FULL)
    assert len(slices) == 1 and list(slices[0].template_residue_repeats) == [1] * 10
    assert "DROPPED" not in capsys.readouterr().err


def test_census_per_chain_and_all_dummy_is_an_event_not_a_refusal(stock_modules, capsys):
    _, pipe = stock_modules
    four_bad = {f"2abc_{c}": (Entry(IDX, f"2abc_{c}"), PARTIAL) for c in "BCDE"}
    out = pipe.process_template_structures_of3({"A": (QUERY, four_bad)})
    assert out == {"A": []}
    err = capsys.readouterr().err
    assert (
        "[openfold3_ob0-opt] TEMPLATES chain=A real=0/4 dropped=4" in err
        and "[openfold3_ob0-opt] TEMPLATE SLOTS ALL DUMMY (A:0/4; dropped: A/2abc_B:unresolved_aligned_residues=4/10"
        in err
    ), err
    assert (
        "refused" not in err
        and templ_guard.CENSUS["all_dummy"] == 1
        and templ_guard.CENSUS["sampled"] == 4
        and templ_guard.CENSUS["real"] == 0
    )


def test_partial_census_is_printed(stock_modules, capsys):
    _, pipe = stock_modules
    three_of_four = {
        "2abc_B": (Entry(IDX, "2abc_B"), PARTIAL),
        "1abc_A": (Entry(IDX, "1abc_A"), FULL),
        "1abc_B": (Entry(IDX, "1abc_B"), FULL),
        "1abc_C": (Entry(IDX, "1abc_C"), FULL),
    }
    out = pipe.process_template_structures_of3(
        {
            "A": (QUERY, three_of_four),
            "B": (chain(range(1, 11), chain_id="B"), {"3abc_X": (Entry(IDX, "3abc_X"), PARTIAL)}),
        }
    )
    assert len(out["A"]) == 3 and out["B"] == []
    err = capsys.readouterr().err
    assert (
        "TEMPLATES chain=A real=3/4 dropped=1" in err
        and "TEMPLATES chain=B real=0/1 dropped=1" in err
        and "refused" not in err
    ), err
    c = templ_guard.counters()
    assert (c["templ_guard"], c["templ_sampled"], c["templ_real"], c["templ_dropped"], c["templ_all_dummy"]) == (
        "on",
        5,
        3,
        2,
        0,
    ), c
    assert c["templ_policy"] == "consume(upstream_0.5.0)", c


def test_untemplated_query_passes_through_silently(stock_modules, capsys):
    _, pipe = stock_modules
    out = pipe.process_template_structures_of3({"A": (QUERY, {}), "B": (chain(range(1, 6), chain_id="B"), {})})
    assert out == {"A": [], "B": []} and capsys.readouterr().err == "" and templ_guard.counters()["templ_sampled"] == 0


def test_install_is_idempotent_and_patches_late_imports(monkeypatch):
    monkeypatch.setitem(templ_guard.CENSUS, "installed", False)
    monkeypatch.delitem(sys.modules, templ_guard.STRUCT_MODULE, raising=False)
    monkeypatch.delitem(sys.modules, templ_guard.PIPELINE_MODULE, raising=False)
    templ_guard.install()
    templ_guard.install()
    assert sys.meta_path.count(templ_guard.FINDER) == 1
    struct = types.ModuleType(templ_guard.STRUCT_MODULE)
    struct.map_token_pos_to_template_residues = lambda *a: None
    struct.align_template_to_query = lambda *a, **k: []
    struct.sample_templates = lambda *a, **k: {}
    templ_guard.patch_struct_module(struct)
    assert (
        struct.map_token_pos_to_template_residues._of3opt_guard
        and struct.align_template_to_query._of3opt_guard
        and struct.sample_templates._of3opt_guard
    )
    templ_guard.patch_struct_module(struct)
    assert not getattr(struct.map_token_pos_to_template_residues.__wrapped__, "_of3opt_guard", False)
    sys.meta_path.remove(templ_guard.FINDER)


def test_finder_is_not_a_kit_hook():
    from openfold3_ob0_opt import env

    assert env.kit_hooks_installed(home=HOME, meta_path=[templ_guard.FINDER]) == []


class FakeChain:
    def __init__(self, chain_ids, aln, ids=(), moltype="PROTEIN", sequence="A" * 10):
        self.chain_ids, self.template_alignment_file_path, self.template_entry_chain_ids = (
            list(chain_ids),
            aln,
            list(ids),
        )
        self.molecule_type, self.sequence = moltype, sequence


def fake_preprocessor(queries, outcome):
    mod = types.ModuleType(templ_guard.PREPROC_MODULE)

    class TemplatePreprocessor:
        moltypes = ("PROTEIN",)

        def __init__(self):
            self.input_set = types.SimpleNamespace(queries=queries)
            self.inputs = None

        def _parse_inference_query_set(self):
            self.inputs = [
                (qn, i)
                for qn, q in self.input_set.queries.items()
                for i, ch in enumerate(q.chains)
                if ch.template_alignment_file_path is not None
            ]

        def _update_inference_query_set(self):
            for qn, q in self.input_set.queries.items():
                for i, ch in enumerate(q.chains):
                    ok, ids = outcome.get((qn, i), (False, []))
                    ch.template_alignment_file_path = Path(f"/cache/{qn}_{i}.npz") if ok else None
                    ch.template_entry_chain_ids = list(ids)

    mod.TemplatePreprocessor = TemplatePreprocessor
    templ_guard.patch_preproc_module(mod)
    return mod.TemplatePreprocessor


def test_a_templated_chain_is_not_consumed_exactly_as_stock_and_named(stock_modules, tmp_path, capsys):
    struct, _ = stock_modules
    ids = ["1abc_A", "2xyz_B"]
    npz = write_cache_entry(tmp_path / "entry", ids)
    arr = structure_array_dir(str(tmp_path / "arrays"), ids)
    assembly = {
        "A": {"template_ids": ids, "cache_entry_file_path": npz},
        "B": {"template_ids": [], "cache_entry_file_path": None},
    }
    kw = dict(n_templates=4, take_top_k=True, template_structure_array_directory=arr, template_file_format="npz")
    stock = struct.sample_templates.__wrapped__
    assert stock(assembly_data=assembly, template_cache_directory=None, chain_id="A", **kw) == {}
    assert struct.sample_templates(assembly_data=assembly, template_cache_directory=None, chain_id="A", **kw) == {}
    err = capsys.readouterr().err
    assert (
        "[openfold3_ob0-opt] TEMPLATES chain=A ids=2 sampled=0: templates parsed but not used for "
        "prediction (as in upstream 0.5.0)" in err
    ), err
    assert (
        struct.sample_templates(assembly_data=assembly, template_cache_directory=None, chain_id="B", **kw) == {}
        and capsys.readouterr().err == ""
    )
    c = templ_guard.counters()
    assert c["templ_ignored"] == 1 and c["templ_sampled"] == 0 and c["templ_policy"] == "consume(upstream_0.5.0)", c
    got = struct.sample_templates(assembly_data=assembly, template_cache_directory=tmp_path, chain_id="A", **kw)
    assert sorted(got) == ids and templ_guard.counters()["templ_ignored"] == 1 and capsys.readouterr().err == ""


def test_a_templated_query_is_accepted_and_parsed_and_the_one_line_is_printed(stock_modules, capsys):
    aln = Path("/aln/q")
    queries = {
        "q1": types.SimpleNamespace(
            chains=[
                FakeChain(["A", "B"], aln, ids=["x2", "x1", "zz"]),
                FakeChain(["C"], aln),
                FakeChain(["L"], None, moltype="LIGAND"),
            ]
        ),
        "q2": types.SimpleNamespace(chains=[FakeChain(["A"], aln)]),
    }
    TP = fake_preprocessor(
        queries, {("q1", 0): (True, ["x1", "x2", "x3"]), ("q1", 1): (False, []), ("q2", 0): (True, ["y1"])}
    )
    pre = TP()
    pre._parse_inference_query_set()
    assert pre.inputs == [("q1", 0), ("q1", 1), ("q2", 0)]
    err = capsys.readouterr().err
    assert (
        err.count("\n") == 1
        and "[openfold3_ob0-opt] TEMPLATES PARSED queries=2 chains=3: templates parsed and used for "
        "prediction (as in upstream 0.5.0)"
        in err
    ), err
    pre._update_inference_query_set()
    err = capsys.readouterr().err
    assert "TEMPLATE INPUT DROPPED query=q1 chain=C reason=preprocess_failed" in err and "refused" not in err, err
    assert queries["q1"].chains[0].template_entry_chain_ids == ["x1", "x2", "x3"] and queries["q2"].chains[
        0
    ].template_entry_chain_ids == ["y1"]
    c = templ_guard.counters()
    assert (
        c["templ_parsed"] == 3
        and c["templ_alive"] == 2
        and c["templ_input_dropped"] == 1
        and c["templ_parsed"] == c["templ_alive"] + c["templ_input_dropped"]
    ), c
    monkeypatch_declared = dict(templ_guard.DECLARED)
    dead = {"q3": types.SimpleNamespace(chains=[FakeChain(["A"], aln), FakeChain(["B"], aln, ids=["nope"])])}
    TP3 = fake_preprocessor(dead, {("q3", 0): (False, []), ("q3", 1): (False, [])})
    pre3 = TP3()
    pre3._parse_inference_query_set()
    pre3._update_inference_query_set()
    err = capsys.readouterr().err
    assert (
        "TEMPLATE INPUT DROPPED query=q3 chain=A reason=preprocess_failed" in err
        and "TEMPLATE INPUT DROPPED query=q3 chain=B reason=preprocess_failed" in err
        and "refused" not in err
    ), err
    assert set(templ_guard.DECLARED) == set(monkeypatch_declared) | {("q3", 0), ("q3", 1)}
    untemplated = fake_preprocessor({"q0": types.SimpleNamespace(chains=[FakeChain(["A"], None)])}, {})()
    untemplated._parse_inference_query_set()
    assert untemplated.inputs == [] and capsys.readouterr().err == ""


def test_featurizer_returns_the_stock_result_for_templated_chains_that_consumed_nothing(
    stock_modules, tmp_path, capsys
):
    _, pipe = stock_modules
    ids = ["1abc_A"]
    npz = write_cache_entry(tmp_path / "entry", ids)
    arr = structure_array_dir(str(tmp_path / "arrays"), ids)
    assembly = {"A": {"template_ids": ids, "cache_entry_file_path": npz}}
    kw = dict(n_templates=4, take_top_k=True, template_structure_array_directory=arr, template_file_format="npz")
    out = pipe.process_template_structures_of3({"A": (QUERY, {})}, assembly_data=assembly, **kw)
    assert out == {"A": []}
    err = capsys.readouterr().err
    assert (
        "TEMPLATES chain=A ids=1 sampled=0: templates parsed but not used for prediction (as in upstream 0.5.0)" in err
        and "refused" not in err
        and "ALL DUMMY" not in err
    ), err
    c = templ_guard.counters()
    assert (c["templ_ignored"], c["templ_sampled"], c["templ_real"], c["templ_all_dummy"]) == (1, 0, 0, 0), c


def test_input_dropped_names_the_cache_entry_the_engine_looked_for(stock_modules, tmp_path, capsys, monkeypatch):
    """Check the cache key reported when a template input is dropped.

    The key follows get_sequence_hash, or build_template_cache_key where it exists.
    """
    import hashlib

    aln = tmp_path / "hits.m8"
    aln.write_text("q\tt\n")
    seq_sha = hashlib.sha256(b"MKV").hexdigest()

    def engine(build: bool):
        queries = {"q": types.SimpleNamespace(chains=[FakeChain(["A"], aln, sequence="MKV")])}
        TP = fake_preprocessor(queries, {("q", 0): (False, [])})
        mod = types.ModuleType(templ_guard.PREPROC_MODULE)
        mod.get_sequence_hash = lambda s: hashlib.sha256(s.encode()).hexdigest()
        if build:
            mod.build_template_cache_key = lambda *, sequence, aln_path=None, cif_paths=None, cif_chain_ids=None: (
                f"seq-{mod.get_sequence_hash(sequence)}.aln-{hashlib.sha256(Path(aln_path).read_bytes()).hexdigest()}"
            )
        monkeypatch.setitem(sys.modules, templ_guard.PREPROC_MODULE, mod)
        pre = TP()
        pre.cache_directory = tmp_path
        pre._parse_inference_query_set()
        capsys.readouterr()
        pre._update_inference_query_set()
        return capsys.readouterr().err

    err = engine(build=False)
    assert f"TEMPLATE INPUT DROPPED query=q chain=A reason=cache_key_miss:{seq_sha}.npz" in err, err
    err = engine(build=True)
    aln_sha = hashlib.sha256(aln.read_bytes()).hexdigest()
    assert f"TEMPLATE INPUT DROPPED query=q chain=A reason=cache_key_miss:seq-{seq_sha}.aln-{aln_sha}.npz" in err, err
    (tmp_path / f"{seq_sha}.npz").write_bytes(b"")
    err = engine(build=True)
    assert f"TEMPLATE INPUT DROPPED query=q chain=A reason=of3_keyed_cache_entry:{seq_sha}.npz" in err, err
    err = engine(build=False)
    assert f"reason=cache_key_miss:{seq_sha}.npz" in err, err


def test_no_line_consumes_or_refuses_templates_and_no_switch_reaches_a_policy():
    """Check that the template policy is not configurable."""
    import inspect
    from openfold3_ob0_opt import cli, modes

    assert (
        templ_guard.policy() == ("consume", "upstream_0.5.0")
        and templ_guard.counters()["templ_policy"] == "consume(upstream_0.5.0)"
    )
    for key, ln in modes.LINES.items():
        assert not hasattr(ln, "templates"), key
    assert list(inspect.signature(templ_guard.install).parameters) == []
    tree = ast.parse(inspect.getsource(templ_guard))
    assert not [n for n in ast.walk(tree) if isinstance(n, ast.Raise)]
    assert "os.environ" not in inspect.getsource(templ_guard)
    ap = cli.build_parser()
    base = ["pred", "--mode", "exact", "--query-json", "q.json", "--output-dir", "o"]
    assert ap.parse_args(base + ["--use-templates", "true"]).use_templates == "true"
