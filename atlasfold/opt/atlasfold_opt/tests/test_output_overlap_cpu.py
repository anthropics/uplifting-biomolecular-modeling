"""CPU tests for `output_overlap`, which runs output processing in a worker process."""

import multiprocessing
import os
import pickle
import threading
import time
import types

import numpy as np
import pytest

from atlasfold_opt.hooks import output_overlap as OO


def _rm():
    """Return (runner_multimer, runner), or skip if AtlasFold is not importable."""
    try:
        from atlasfold import runner_multimer as RM
        from atlasfold import runner as R
    except ImportError as e:
        pytest.skip(f"atlasfold's stock host modules are not importable here ({type(e).__name__}: {e})")
    return RM, R


# Keep these functions at module level so the worker process can unpickle them.
def scripted_make_outputs(*, complex_input, out, batch_idx, num_samples, seed):
    time.sleep(0.002)  # Keep the recorded output processing time above zero.
    res = {}
    for i in range(num_samples):
        score = float(out["plddt"][batch_idx, i, : complex_input.num_residues].mean())
        res[(int(seed), i)] = types.SimpleNamespace(
            name=complex_input.name,
            num_residues=complex_input.num_residues,
            ranking_score=score,
            seed=int(seed),
            sample=i,
            coords=out["sample_coords"][batch_idx, i, : complex_input.num_residues].copy(),
            pid=os.getpid(),
        )
    return res


def raising_make_outputs(*, complex_input, out, batch_idx, num_samples, seed):
    # Fail only in the worker, since the caller handles the last batch.
    if multiprocessing.parent_process() is not None:
        raise FloatingPointError(f"scripted outputs failure on {complex_input.name}")
    return scripted_make_outputs(
        complex_input=complex_input, out=out, batch_idx=batch_idx, num_samples=num_samples, seed=seed
    )


def always_raising_make_outputs(*, complex_input, **_):
    raise FloatingPointError(f"scripted outputs failure on {complex_input.name}")


def crashing_make_outputs(*, complex_input, out, batch_idx, num_samples, seed):
    if multiprocessing.parent_process() is not None:
        os._exit(7)
    return scripted_make_outputs(
        complex_input=complex_input, out=out, batch_idx=batch_idx, num_samples=num_samples, seed=seed
    )


def marker_writer(out_dir, output, format, save_confidence_arrays=False, save_distogram=False):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"early.{format}.txt").write_text(f"{output.name} {time.time():.6f} pid={os.getpid()}\n")
    return {"record": output.name, "pid": os.getpid()}


class _Scripted:
    """Replace the runner's featurize, forward and output steps with scripted stubs."""

    def __init__(self, runner, fwd_sleep=0.0, fail_at=None, post=scripted_make_outputs):
        self.log, self.lock, self.n_fwd = [], threading.Lock(), 0
        self.fwd_sleep, self.fail_at = fwd_sleep, fail_at
        runner._make_batch_features = self.make_batch_features
        runner.model_run = self.model_run
        runner._make_outputs = post

    def _rec(self, *w):
        with self.lock:
            self.log.append((threading.current_thread().name,) + w)

    def make_batch_features(self, complexes, bucket_length):
        self._rec("feat", tuple(c.name for c in complexes), int(bucket_length))
        return {
            "names": [c.name for c in complexes],
            "L": int(bucket_length),
            "aatype": np.zeros((len(complexes), int(bucket_length)), np.int64),
        }

    def model_run(self, feat, *, seed, num_samples, num_recycles, mlm_prob, sampling_config, return_distogram=False):
        self._rec("fwd", tuple(feat["names"]), int(seed))
        self.n_fwd += 1
        if self.fail_at is not None and self.n_fwd == self.fail_at:
            raise FloatingPointError("scripted forward failure")
        time.sleep(self.fwd_sleep)
        B, L = len(feat["names"]), feat["L"]
        rs = np.random.RandomState(seed * 7919 + L * 31 + B)
        out = {
            "plddt": rs.rand(B, num_samples, L).astype(np.float32),
            "sample_coords": rs.rand(B, num_samples, L, 3).astype(np.float32),
        }
        if return_distogram:
            out["distogram.logits"] = rs.rand(B, L, L, 3).astype(np.float32)
            out["distogram.boundaries"] = np.linspace(2.0, 22.0, 2).astype(np.float32)
        return out


def _new_runner(**kw):
    RM, _R = _rm()
    cls = RM.MultimerFoldingRunner
    r = cls.__new__(cls)
    r.model, r.device = None, "cpu"
    return RM, cls, r, _Scripted(r, **kw)


def _inputs(RM):
    seqs = {
        "a40": "A" * 40,
        "b45": "C" * 45,
        "c130": "D" * 130,
        "d61": "E" * 61,
        "e260": "F" * 120 + "G" * 140,
        "f33": "H" * 33,
        "g600": "K" * 600,
    }
    return [RM.MultimerInput(n, [s[: len(s) // 2], s[len(s) // 2 :]]) for n, s in seqs.items()]


def _summ(batches):
    out = []
    for batch in batches:
        for fo in batch:
            keys = sorted(fo.outputs)
            out.append(
                (
                    fo.name,
                    fo.length,
                    tuple(fo.ranking),
                    tuple((k, round(fo.outputs[k].ranking_score, 7), fo.outputs[k].coords.tobytes()) for k in keys),
                    tuple((s, v.tobytes()) for s, v in sorted(fo.distogram_logits.items())),
                    None if fo.distogram_boundaries is None else fo.distogram_boundaries.tobytes(),
                )
            )
    return out


def _pids(batches):
    return {s.pid for batch in batches for fo in batch for s in fo.outputs.values()}


KW = dict(
    num_samples=3,
    seeds=[11, 12],
    num_recycles=1,
    mlm_prob=0.2,
    sampling_config=None,
    length_buckets=None,
    max_tokens_per_batch=256,
    return_distogram=True,
)


def _reference(n_inputs=None, **over):
    """Run upstream's batch generator on a scripted runner."""
    RM, cls, r0, s0 = _new_runner()
    stock = getattr(cls.fold_iter_batch, "__wrapped_stock__", cls.fold_iter_batch)
    return RM, list(stock(r0, _inputs(RM)[:n_inputs], **dict(KW, **over))), s0


@pytest.fixture
def installed(monkeypatch):
    RM, R = _rm()
    monkeypatch.delenv(OO.ENV_SWITCH, raising=False)
    assert not hasattr(RM.MultimerFoldingRunner.fold_iter_batch, "__wrapped_stock__")
    ins = OO.install("exact", "atlasfold-opt", {})
    assert ins.applied, ins.reason
    try:
        yield ins
    finally:
        OO.uninstall(stop=False)


def teardown_module(module):
    OO.stop_worker()


def test_digest_table_matches_stock_src():
    _rm()
    assert OO.changed_sources() == {}


def test_pipeline_yields_the_stock_batches_bit_for_bit(installed):
    RM, ref, s0 = _reference()
    threads_before = {t.ident for t in threading.enumerate()}
    RM, cls, r1, s1 = _new_runner(fwd_sleep=0.02)
    got = list(r1.fold_iter_batch(_inputs(RM), **KW))
    assert len(ref) >= 3
    assert _summ(got) == _summ(ref)
    calls = lambda log: [e[1:] for e in log]
    assert calls(s1.log) == calls(s0.log)
    main = threading.current_thread().name
    assert {e[0] for e in s1.log} == {main}
    assert os.getpid() not in _pids(got[:-1]) and len(_pids(got[:-1])) == 1
    assert _pids(got[-1:]) == {os.getpid()}
    assert {t.ident for t in threading.enumerate()} <= threads_before
    led = installed.facts["ledger"]
    assert (
        led.served == len(ref) and led.get("queued") == len(ref) - 1 and led.get("last") == 1 and not led.get("inline")
    )
    assert 1 <= led.get("max_inflight") <= OO.MAX_INFLIGHT + 1
    assert led.get("post_s") > 0 and led.get("worker") == "process" and led.get("threads") == 0
    assert installed.gates[0]().ok
    line = installed.lines[0]()
    for tok in (
        "output_overlap", "worker=process", "queued=", "last=", "overlapped_s=", "wait_s=", "boot_wait_s=", "threads=0",
    ):
        assert tok in line, (tok, line)


def test_single_input_single_seed(installed):
    RM, ref1, _ = _reference(1, seeds=5, return_distogram=False)
    RM, cls, r1, _s = _new_runner()
    got = list(r1.fold_iter_batch(_inputs(RM)[:1], **dict(KW, seeds=5, return_distogram=False)))
    assert len(got) == 1 and _summ(got) == _summ(ref1)


def test_forward_error_yields_the_finished_batches_then_raises(installed):
    RM, ref, _ = _reference()
    RM, cls, r, s = _new_runner(fail_at=3)  # Two seeds per batch, so the third forward call fails after batch 1.
    gen = r.fold_iter_batch(_inputs(RM), **KW)
    got = []
    with pytest.raises(FloatingPointError, match="scripted forward failure"):
        for b in gen:
            got.append(b)
    assert len(got) == 1 and _summ(got) == _summ(ref[:1])


def test_an_error_in_the_output_code_is_raised_in_the_caller(installed):
    RM, cls, r, s = _new_runner(post=always_raising_make_outputs)
    with pytest.raises(FloatingPointError, match="scripted outputs failure"):
        list(r.fold_iter_batch(_inputs(RM), **KW))


def test_worker_exception_recomputes_on_the_caller_by_name(installed):
    RM, cls, r, s = _new_runner(post=raising_make_outputs)
    assert sum(map(len, r.fold_iter_batch(_inputs(RM), **KW))) == len(_inputs(RM))
    led = installed.facts["ledger"]
    assert "worker:error" in led.fallbacks and not installed.gates[0]().ok


def test_worker_death_recomputes_on_the_caller_by_name(installed):
    RM, ref, _ = _reference()
    RM, cls, r, s = _new_runner(post=crashing_make_outputs)
    got = list(r.fold_iter_batch(_inputs(RM), **KW))
    assert _summ(got) == _summ(ref)
    led = installed.facts["ledger"]
    assert any(k.startswith("worker:") for k in led.fallbacks) and led.get("inline") >= 1
    assert not installed.gates[0]().ok
    w = OO.start_worker(led)
    assert w is not None and w.usable()


def test_early_close_then_a_fresh_call(installed):
    RM, ref, _ = _reference()
    RM, cls, r, s = _new_runner(fwd_sleep=0.01)
    gen = r.fold_iter_batch(_inputs(RM), **KW)
    first = next(gen)
    assert len(first) >= 1
    gen.close()
    assert s.n_fwd <= 2 * (OO.MAX_INFLIGHT + 2)
    RM, cls, r2, s2 = _new_runner()
    got = list(r2.fold_iter_batch(_inputs(RM), **KW))
    assert _summ(got) == _summ(ref)
    assert not any(t.name == OO.WORKER_NAME for t in threading.enumerate())


def test_stock_validation_errors_verbatim(installed):
    RM, cls, r, _s = _new_runner()
    with pytest.raises(ValueError, match="No inputs provided"):
        list(r.fold_iter_batch([], **KW))
    with pytest.raises(ValueError, match="No seeds provided"):
        list(r.fold_iter_batch(_inputs(RM), **dict(KW, seeds=[])))
    with pytest.raises(ValueError, match="num_samples must be positive"):
        list(r.fold_iter_batch(_inputs(RM), **dict(KW, num_samples=0)))


def test_env_switch_runs_the_stock_body_counted(installed, monkeypatch):
    monkeypatch.setenv(OO.ENV_SWITCH, "0")
    assert OO.enabled() is False
    RM, cls, r, s = _new_runner()
    got = list(r.fold_iter_batch(_inputs(RM), **KW))
    assert len(got) >= 3 and {e[0] for e in s.log} == {threading.current_thread().name} and _pids(got) == {os.getpid()}
    assert installed.facts["ledger"].fallbacks.get("disabled") == 1


def test_writer_memo_serves_the_precomputed_text_byte_for_byte(installed):
    RM, _R = _rm()
    from atlasfold.common import protein

    rs = np.random.RandomState(3)
    chains = [
        protein.Protein.create(
            name=n,
            sequence=q,
            coordinates=(rs.rand(len(q), 14, 3) * 20).astype(np.float32),
            b_factors=(rs.rand(len(q)) * 100).astype(np.float32),
        )
        for n, q in (("A", "MKV"), ("B", "GAS"))
    ]
    N = 6
    sample = RM.ProteinMultimerOutput(
        name="t",
        chains=chains,
        seed=1,
        sample_index=0,
        plddt=rs.rand(N).astype(np.float32),
        pae=rs.rand(N, N).astype(np.float32),
        pde=rs.rand(N, N).astype(np.float32),
        ptm=0.5,
        iptm=0.4,
        fraction_disordered=0.1,
        chain_ptm=[0.5, 0.6],
        interface_iptm={(0, 1): 0.3},
    )
    stock_text = protein.ProteinMultimer.to_mmcif(sample, model="multimer")
    assert OO.MEMO_ATTR not in sample.__dict__ and sample.to_mmcif(model="multimer") == stock_text
    assert OO._precompute(sample, "cif") == 1 and "confidence_scores" in sample.__dict__
    back = pickle.loads(pickle.dumps(sample))
    led = installed.facts["ledger"]
    n0 = int(led.get("memo_served", 0) or 0)
    assert back.to_mmcif(model="multimer") == stock_text and int(led.get("memo_served")) == n0 + 1
    assert back.to_mmcif(model="monomer") == protein.ProteinMultimer.to_mmcif(sample, model="monomer")
    assert back.confidence_scores == sample.confidence_scores and back.to_pdb(
        model="multimer"
    ) == protein.ProteinMultimer.to_pdb(sample, model="multimer")


def test_monomer_runner_is_stock_by_name(installed):
    _RM, R = _rm()
    f = R.FoldingRunner.fold_iter_batch
    assert hasattr(f, "__wrapped_stock__") and "stock_by_name" in f.__qualname__


def test_install_refuses_when_not_innermost(installed):
    ins2 = OO.install("exact", "atlasfold-opt", {})
    assert not ins2.applied and ins2.reason.startswith("not_innermost:")


def test_registry_modes_installers():
    from atlasfold_opt import modes, registry
    from atlasfold_opt.hooks import installers

    assert "output_overlap" in installers() and registry.LEVERS["output_overlap"]["cls"] == "exact"
    assert tuple(registry.LEVERS["output_overlap"]["expected"]) == ("disabled", "runner:monomer", "patched")
    for mode in (modes.EXACT, modes.FAST, modes.BIG):
        row = modes.MODES[mode]
        assert "output_overlap" in row and row.index("output_overlap") < row.index("lever_report")
    assert "output_overlap" not in modes.PLANNED.get(modes.EXACT, [])


def test_phase_labels_name_the_batch_being_forwarded(installed):
    from atlasfold_opt import phase_timing as PT

    RM, cls, r, s = _new_runner()
    cls._iter_batch = (
        PT.batch_recorder(cls.__dict__["_iter_batch"])
        if not getattr(cls._iter_batch, "_afo_phase", None)
        else cls._iter_batch
    )
    seen = []
    fwd = s.model_run

    def model_run(feat, **k):
        seen.append((PT._STATE["item"], "+".join(feat["names"])))
        return fwd(feat, **k)

    r.model_run = model_run
    ins = _inputs(RM)[:3]
    list(cls.fold_iter_batch(r, ins, **KW))
    on = list(seen)
    seen.clear()
    stock = cls.fold_iter_batch.__wrapped_stock__
    list(stock(r, ins, **KW))
    off = list(seen)
    assert on and off and [b for _, b in on] == [b for _, b in off]
    assert all(label == batch for label, batch in on), on
    assert all(label == batch for label, batch in off), off


def test_each_records_files_exist_before_the_next_forward_returns(installed, monkeypatch, tmp_path):
    RM, cls, r, s = _new_runner(fwd_sleep=2.5)
    monkeypatch.setattr(
        OO,
        "write_opts",
        lambda argv=None: {
            "out_dir": str(tmp_path),
            "format": "cif",
            "save_confidence_arrays": False,
            "save_distogram": False,
            "writer": "atlasfold_opt.tests.test_output_overlap_cpu:marker_writer",
        },
    )
    seen_at_return, forwarded = [], []
    fwd = s.model_run

    def model_run(feat, **k):
        out = fwd(feat, **k)
        deadline = time.time() + 10.0
        want = set(forwarded)
        while want and time.time() < deadline and not all((tmp_path / n / "early.cif.txt").exists() for n in want):
            time.sleep(0.05)
        seen_at_return.append({n for n in want if (tmp_path / n / "early.cif.txt").exists()})
        forwarded.extend(feat["names"])
        return out

    r.model_run = model_run
    by_name = {i.name: i for i in _inputs(RM)}
    ins = [by_name["a40"], by_name["c130"], by_name["e260"]]
    batches = list(cls.fold_iter_batch(r, ins, **dict(KW, seeds=[11], max_tokens_per_batch=512)))
    assert len(batches) == 3 and len(seen_at_return) == 3
    assert seen_at_return[1] == set(forwarded[:1]), (seen_at_return, forwarded)
    assert seen_at_return[2] == set(forwarded[:2]), (seen_at_return, forwarded)
    L = installed.facts["ledger"]
    assert (
        int(L.get("early_written")) == 2 and L.get("early_by") == "worker" and L.get("early_failed", None) in (None, 0)
    )
    import pathlib

    m_before = {n: (tmp_path / n / "early.cif.txt").stat().st_mtime_ns for n in forwarded[:2]}
    assert not (tmp_path / forwarded[2] / "early.cif.txt").exists()
    recs = {}
    for outs in batches:
        for o in outs:
            recs[o.name] = OO.loop_write(pathlib.Path(str(tmp_path)) / o.name, o, "cif", False, False)
    assert {n: (tmp_path / n / "early.cif.txt").stat().st_mtime_ns for n in forwarded[:2]} == m_before
    assert all(recs[n]["record"] == n and recs[n]["pid"] != os.getpid() for n in forwarded[:2])
    assert (tmp_path / forwarded[2] / "early.cif.txt").exists() and recs[forwarded[2]]["pid"] == os.getpid()
    assert int(L.get("written_once")) == 2 and int(L.get("loop_written")) == 1 and OO.WRITTEN == {}


def test_stock_writer_is_the_cli_function_itself(monkeypatch):
    _rm()
    import inspect, atlasfold.cli.multimer as M

    fn = OO.stock_writer()
    pristine = [
        c
        for c in M.run.__code__.co_consts
        if hasattr(c, "co_name") and c.co_name == "write_outputs" and "_afo_output_overlap_write" not in c.co_names
    ]
    assert fn.__code__ is (pristine[0] if pristine else OO._GUARD["stock_code"]) and fn.__globals__ is vars(M)
    assert str(inspect.signature(fn)) == "(out_dir, output, format, save_confidence_arrays=False, save_distogram=False)"
    args = types.SimpleNamespace(out_dir="/o", format="pdb", save_confidence_arrays=False, save_distogram=False)
    exec("def run(args): return OO.write_opts()", as_the_cli := {"__spec__": M.__spec__, "OO": OO})
    monkeypatch.setattr("sys.argv", ["script.py", "--out-dir", "o"])
    assert as_the_cli["run"](args) == dict(vars(args), writer="stock")
    assert OO.write_opts() == {}  # Called outside the CLI, so nothing is written early.


def test_cli_loop_writer_is_guarded_to_write_each_record_once(installed, tmp_path, monkeypatch):
    import types, pathlib, atlasfold.cli.multimer as M

    L = installed.facts["ledger"]
    assert L.get("loop_write") == "guarded" and OO.guard_cli_loop() == "guarded"
    codes = [c for c in M.run.__code__.co_consts if isinstance(c, types.CodeType) and c.co_name == "write_outputs"]
    assert len(codes) == 1 and "_afo_output_overlap_write" in codes[0].co_names and not codes[0].co_freevars
    assert getattr(codes[0], "co_qualname", "run.<locals>.write_outputs") == "run.<locals>.write_outputs"
    assert vars(M)["_afo_output_overlap_write"] is OO.loop_write
    assert (
        OO.stock_writer().__code__ is OO._GUARD["stock_code"]
        and "_afo_output_overlap_write" not in OO.stock_writer().__code__.co_names
    )
    f = types.FunctionType(codes[0], vars(M), "write_outputs", (False, False))
    monkeypatch.setattr(
        OO,
        "write_opts",
        lambda argv=None: {
            "out_dir": str(tmp_path),
            "format": "cif",
            "writer": "atlasfold_opt.tests.test_output_overlap_cpu:marker_writer",
        },
    )
    target = pathlib.Path(str(tmp_path)) / "recA"
    OO.WRITTEN[os.path.abspath(str(target))] = {"record": "recA", "pid": -1}
    out = types.SimpleNamespace(name="recA")
    assert f(target, out, "cif") == {"record": "recA", "pid": -1} and not (target / "early.cif.txt").exists()
    assert f(target, out, "cif")["pid"] == os.getpid() and (target / "early.cif.txt").exists()
