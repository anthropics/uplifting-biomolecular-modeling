"""Tests for sharing model-input features across ranks in row-sharded runs.

Tests that exchange features use a 2-rank gloo group on CPU.
"""

import contextlib
import io
import os
import re
import sys
import tempfile
import unittest
from unittest import mock

try:
    from opt_core.mem.rowpair import RowpairRefused, launch as RL, rankdata as RK
except ImportError as _e:  # Skip if opt_core lacks the row-sharding module.
    raise unittest.SkipTest(
        f"producer_missing:opt_core.mem.rowpair.rankdata ({_e}): the feats census tests need the pinned opt_core"
    )
from esmfold2_opt import rowpair, rowpair_feats as RF


def _torch_or_skip():
    try:
        import torch
        import torch.distributed  # noqa: F401
    except Exception as e:  # noqa: BLE001
        raise unittest.SkipTest(
            f"torch (+ torch.distributed) is not importable here ({type(e).__name__}: {e}): test skipped by name"
        )
    return torch


class Words(unittest.TestCase):
    def test_census_words(self):
        self.assertEqual(RF.WHAT, "feats")
        self.assertEqual(RF.FORM_PER_RANK, "per_rank")
        self.assertIn(RF.FORM_PER_RANK, RK.DATA_FORMS)
        self.assertEqual(RF.WORD_FORM, "data_form")
        self.assertEqual(RF.WORD_EQUAL, "feats_ranks_equal")
        self.assertEqual(
            set(RF.fold_fields()),
            {
                "data_form", "feats_digest", "feats_ranks_equal", "feats_excluded", "feats_none", "feats_tensor_leaves",
                "feats_nontensor_leaves", "feats_unhashed",
            },
        )
        self.assertIn("num_loops", RF.CALL_SETTINGS)
        self.assertIn("num_sampling_steps", RF.CALL_SETTINGS)
        self.assertIn("early_exit", RF.CALL_SETTINGS)
        self.assertEqual(RF.FORM_BCAST, "rank0_bcast")
        self.assertIn(RF.FORM_BCAST, RK.DATA_FORMS)
        self.assertEqual(RF.SRC, 0)
        self.assertEqual(RF.CHAINS_KEY, "chain_infos")

    def test_p1_leaves_the_builder_untouched(self):
        class Untouchable:
            def __getattr__(self, name):
                raise AssertionError(f"install(P=1) read model.{name}")

        class Builder:
            def prepare_input(self, input, seed=None, device=None):
                return {"x": input}, []

        b = Builder()
        before = (b.prepare_input, dict(vars(b)))
        for rep in (rowpair.install(Untouchable(), 1, builder=b), rowpair.install_rank(Untouchable(), 1, builder=b)):
            self.assertEqual(rep["sharding"], "none")
            self.assertEqual(rep["data_form"], "per_rank")
            self.assertEqual(rep["patches"], [])
        self.assertEqual(b.prepare_input, before[0])
        self.assertEqual(dict(vars(b)), before[1])
        self.assertNotIn("prepare_input", vars(b))
        self.assertEqual(rowpair.PATCHES.names(), [])

    def test_the_binding_is_outermost_and_restorable(self):
        torch = _torch_or_skip()
        RF.reset()

        class Builder:
            def prepare_input(self, input, seed=None, device=None):
                raise AssertionError("the class method is under the instance wrappers")

        b = Builder()
        calls = []

        def cached(input, seed=None, device=None):
            calls.append((input, seed, device))
            return {"token_attention_mask": torch.ones(1, 4, dtype=torch.bool)}, ["chains"]

        b.prepare_input = cached
        rowpair.PATCHES.replace(b, "prepare_input", RF.prepare_input_rank0(b.prepare_input))
        try:
            self.assertEqual(RF.STATE["form"], "rank0_bcast")
            self.assertEqual(getattr(b.prepare_input, "_esmfold2_opt_data_form", None), "rank0_bcast")
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                feats, chains = b.prepare_input("spi", seed=3, device="cpu")
            self.assertEqual(calls, [("spi", 3, "cpu")])
            self.assertEqual(chains, ["chains"])
            self.assertEqual(list(feats), ["token_attention_mask"])
            self.assertIn(
                "[esmfold2-opt] rowpair feats: data_form=rank0_bcast src=0 rank=0 call=1 N=4 keys=1 digest=",
                err.getvalue(),
            )
            self.assertIn(" feats_ranks_equal=n/a feats_status=ok ", err.getvalue())
            self.assertIn(" feat_s=", err.getvalue())
            self.assertEqual(RF.fold_fields()["data_form"], "rank0_bcast")
        finally:
            rowpair.PATCHES.restore()
            RF.reset()
        self.assertIs(b.prepare_input, cached)

    def test_no_group_no_census(self):
        torch = _torch_or_skip()
        RF.reset()
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rec = RF.census_per_rank({"token_index": torch.arange(6)[None], "num_loops": 2, "msa": None})
        self.assertIsNone(rec)
        self.assertEqual(err.getvalue(), "")
        self.assertEqual(
            RF.fold_fields(),
            {
                "data_form": "per_rank",
                "feats_digest": None,
                "feats_ranks_equal": None,
                "feats_excluded": None,
                "feats_none": None,
                "feats_tensor_leaves": None,
                "feats_nontensor_leaves": None,
                "feats_unhashed": None,
            },
        )
        self.assertEqual(rowpair.report()["data_form"], "per_rank")

    def test_digest_view_names_what_it_leaves_aside(self):
        torch = _torch_or_skip()
        base = {"token_index": torch.arange(6)[None], "ref_pos": torch.linspace(0, 1, 18).reshape(1, 6, 3)}
        fd, excluded, none = RF.digest_inputs(base)
        d0 = fd.digest
        self.assertEqual(
            (len(d0), excluded, none, fd.words()),
            (64, (), (), "tensor_leaves=2 nontensor_leaves=0 nontensor_unhashed=none"),
        )
        self.assertEqual(d0, RK.feature_digest(base))
        self.assertEqual(RF.feature_digest(base), d0)
        fd2, excluded2, none2 = RF.digest_inputs(
            {
                **base,
                "num_loops": 2,
                "num_sampling_steps": 200,
                "early_exit": False,
                "msa": None,
                "lm_hidden_states": None,
            }
        )
        self.assertEqual(fd2.digest, d0)
        self.assertEqual(excluded2, ("early_exit", "num_loops", "num_sampling_steps"))
        self.assertEqual(none2, ("lm_hidden_states", "msa"))
        self.assertTrue(set(excluded2) <= set(RF.CALL_SETTINGS))
        self.assertNotEqual(RF.feature_digest({**base, "ref_pos": base["ref_pos"].double()}), d0)
        self.assertNotEqual(RF.feature_digest({**base, "ref_pos": base["ref_pos"].reshape(1, 3, 6)}), d0)
        flipped = base["ref_pos"].clone()
        flipped.view(torch.uint8)[0, 0, 0] ^= 1
        self.assertNotEqual(RF.feature_digest({**base, "ref_pos": flipped}), d0)
        self.assertNotEqual(RF.feature_digest({**base, "msa": torch.zeros(1, 1, 6, dtype=torch.long)}), d0)
        self.assertNotEqual(RF.feature_digest({**base, "recycle": 3}), d0)
        self.assertNotEqual(RF.feature_digest({**base, "templates": [base["ref_pos"]]}), d0)
        fd3, _, _ = RF.digest_inputs({**base, "handle": object()})
        self.assertEqual(fd3.unhashed, ("/handle:object",))
        self.assertIn("nontensor_unhashed=/handle:object", fd3.words())


def _mp(P, entry, *args, run_timeout_s=600):
    return RL.run_sharded(
        P, entry, *args, mode="big", backend="gloo", cpu_ok=True, nccl_timeout_s=120, run_timeout_s=run_timeout_s
    )


def _feats(torch, N=12):
    return {
        "token_index": torch.arange(N)[None],
        "ref_pos": torch.linspace(0, 1, 3 * N * 3).reshape(1, 3 * N, 3),
        "token_bonds": torch.zeros(1, N, N, 1),
        "token_attention_mask": torch.ones(1, N, dtype=torch.bool),
        "msa": torch.zeros(1, 1, N, dtype=torch.long),
        "lm_hidden_states": None,
        "num_loops": 2,
        "num_sampling_steps": 8,
    }


def _entry_census(flip_rank1: bool):
    """Compare input-feature hashes across ranks and gather each rank's results."""
    import torch
    from opt_core.mem.rowpair import dist as RD

    P, rank = RD.world()
    call = _feats(torch)
    if flip_rank1 and rank == 1:
        t = call["ref_pos"].clone()
        t.view(torch.uint8)[0, 5, 1] ^= 4
        call["ref_pos"] = t
    RF.reset()
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        rec = RF.census_per_rank(call)
        rec2 = RF.census_per_rank(call)
    fields = RF.fold_fields()
    return RD.comm().allgather_obj(
        {"rank": rank, "P": P, "rec": rec, "rec2_call": rec2["call"], "text": err.getvalue(), "fields": fields}
    )


class CensusUnderGloo(unittest.TestCase):
    def setUp(self):
        _torch_or_skip()

    def test_equal_inputs_agree_on_every_rank(self):
        allv = _mp(2, _entry_census, False)
        self.assertEqual(len(allv), 2)
        d0 = allv[0]["rec"]["digest"]
        for r, v in enumerate(allv):
            rec = v["rec"]
            self.assertEqual((rec["form"], rec["rank"], rec["P"], rec["call"], rec["keys"]), ("per_rank", r, 2, 1, 5))
            self.assertTrue(rec["equal"])
            self.assertEqual(rec["digest"], d0)
            self.assertEqual(v["rec2_call"], 2)
            lines = [ln for ln in v["text"].splitlines() if ln.startswith("[esmfold2-opt] [feats] ")]
            self.assertEqual(len(lines), 2, v["text"])
            self.assertEqual(
                lines[0],
                f"[esmfold2-opt] [feats] rank {r} digest {d0[:16]} feats_ranks_equal=yes ranks=2 "
                f"digests={d0[:16]},{d0[:16]}",
            )
            self.assertEqual(
                v["fields"],
                {
                    "data_form": "per_rank",
                    "feats_digest": d0[:16],
                    "feats_ranks_equal": "yes",
                    "feats_excluded": "num_loops,num_sampling_steps",
                    "feats_none": "lm_hidden_states",
                    "feats_tensor_leaves": 5,
                    "feats_nontensor_leaves": "none",
                    "feats_unhashed": "none",
                },
            )

    def test_one_byte_flipped_on_rank1_is_named_on_both_ranks_and_refuses_nothing(self):
        allv = _mp(2, _entry_census, True)
        d = [v["rec"]["digest"] for v in allv]
        self.assertNotEqual(d[0], d[1])
        for r, v in enumerate(allv):
            self.assertFalse(v["rec"]["equal"])
            self.assertIn(
                f"[esmfold2-opt] [feats] rank {r} digest {d[r][:16]} feats_ranks_equal=no ranks=2 "
                f"digests={d[0][:16]},{d[1][:16]}",
                v["text"],
            )
            self.assertEqual(v["fields"]["feats_ranks_equal"], "no")


class Chain(object):
    def __init__(self, chain_id, n):
        self.chain_id, self.asym_id, self.tokens = chain_id, n, list(range(n))

    def __eq__(self, other):
        return isinstance(other, Chain) and vars(self) == vars(other)


def _oom_class():
    import torch

    return getattr(torch, "OutOfMemoryError", None) or torch.cuda.OutOfMemoryError


def _entry_bcast(case: str):
    """Run featurise_rank0 on every rank for `case` and gather each rank's report."""
    import torch
    from opt_core.mem.rowpair import dist as RD

    P, rank = RD.world()
    feats = {k: v for k, v in _feats(torch).items() if torch.is_tensor(v)}
    chains = [Chain("A", 5), Chain("B", 7)]
    inner_calls = []
    built = {}

    def inner_rank0(input, seed=None, device=None):
        inner_calls.append((input, seed, str(device)))
        if case == "rank0_raises":
            raise ValueError("no CCD entry for ligand ZZZ")
        if case == "rank0_ooms":
            raise _oom_class()("CUDA out of memory. Tried to allocate 30.00 GiB")
        if case == "not_a_pair":
            return dict(feats)
        if not built:
            built["pair"] = ({k: v.clone() for k, v in feats.items()}, list(chains))
        return built["pair"]

    def inner_rank1(input, seed=None, device=None):
        raise AssertionError("a rank > 0 featurised")

    RF.reset()
    if case == "corrupt_rank1" and rank == 1:  # Corrupt one feature on rank 1 after the broadcast.
        split = RF._split

        def corrupting(tree):
            f, c = split(tree)
            f["msa"] = f["msa"] + 1
            return f, c

        RF._split = corrupting
    n_calls = 2 if case == "two_calls" else 1
    err = io.StringIO()
    try:
        digests, recs = [], []
        with contextlib.redirect_stderr(err):
            for _ in range(n_calls):
                got_feats, got_chains = RF.featurise_rank0(
                    inner_rank0 if rank == 0 else inner_rank1, "spi", seed=7, device="cpu"
                )
                digests.append(RF.feature_digest(got_feats))
                recs.append(RF.STATE["last"])
        out = {
            "rank": rank,
            "raised": None,
            "digest": digests[-1],
            "digests": digests,
            "keys": sorted(got_feats),
            "chains_equal": got_chains == chains,
            "chains_type": type(got_chains[0]).__name__,
            "devices": sorted({str(v.device) for v in got_feats.values()}),
            "want_digest": RF.feature_digest(feats),
            "rec": recs[-1],
            "calls_seen": [r["call"] for r in recs],
            "state_calls": RF.STATE["calls"],
            "text": err.getvalue(),
            "inner_calls": inner_calls,
        }
    except RowpairRefused as e:
        out = {
            "rank": rank,
            "raised": str(e),
            "raised_type": type(e).__name__,
            "cause": type(e.__cause__).__name__ if e.__cause__ is not None else None,
            "inner_calls": inner_calls,
            "text": err.getvalue(),
        }
    except Exception as e:
        out = {
            "rank": rank,
            "raised": str(e),
            "raised_type": type(e).__name__,
            "cause": None,
            "inner_calls": inner_calls,
            "text": err.getvalue(),
        }
    return RD.comm().allgather_obj(out)


class Rank0FeaturisesUnderGloo(unittest.TestCase):
    def setUp(self):
        _torch_or_skip()

    def test_rank1_receives_rank0s_features_byte_identical_and_never_featurises(self):
        allv = _mp(2, _entry_bcast, "ok")
        self.assertEqual(len(allv), 2)
        r0, r1 = allv
        self.assertIsNone(r0["raised"], r0)
        self.assertIsNone(r1["raised"], r1)
        self.assertEqual([tuple(c) for c in r0["inner_calls"]], [("spi", 7, "cpu")])
        self.assertEqual(r1["inner_calls"], [])
        self.assertEqual(r0["digest"], r0["want_digest"])
        self.assertEqual(r1["digest"], r0["digest"])
        self.assertEqual(r1["keys"], r0["keys"])
        self.assertNotIn("chain_infos", r1["keys"])
        self.assertTrue(r0["chains_equal"])
        self.assertTrue(r1["chains_equal"])
        self.assertEqual(r1["chains_type"], "Chain")
        self.assertEqual(r1["devices"], ["cpu"])
        for r, v in enumerate(allv):
            rec = v["rec"]
            self.assertEqual(
                (
                    rec["form"], rec["src"], rec["rank"], rec["P"], rec["call"], rec["N"], rec["keys"],
                    rec["equal"], rec["status"],
                ),
                ("rank0_bcast", 0, r, 2, 1, 12, 5, True, "ok"),
            )
            self.assertEqual(rec["tensors"], 5)
            self.assertIn(
                f"[esmfold2-opt] rowpair feats: data_form=rank0_bcast src=0 rank={r} call=1 N=12 keys=5 "
                f"digest={r0['digest'][:16]} feats_ranks_equal=yes feats_status=ok tensors=5 gib=",
                v["text"],
            )
            self.assertIn(" rng=carried ", v["text"])
            self.assertEqual(v["text"].count("rowpair feats:"), 1, v["text"])
            self.assertIn(
                " excluded=none none=none tensor_leaves=5 nontensor_leaves=0 nontensor_unhashed=none", v["text"]
            )
            self.assertEqual((tuple(rec["excluded"]), tuple(rec["none"])), ((), ()))
        self.assertIsNotNone(r0["rec"]["feat_s"])
        self.assertIsNone(r1["rec"]["feat_s"])
        self.assertIn("feat_s=none", r1["text"])

    def test_two_consecutive_calls_are_two_hand_overs_in_step(self):
        allv = _mp(2, _entry_bcast, "two_calls")
        r0, r1 = allv
        for r, v in enumerate(allv):
            self.assertIsNone(v["raised"], v)
            self.assertEqual(v["calls_seen"], [1, 2])
            self.assertEqual(v["state_calls"], 2)
            self.assertEqual(v["digests"], [r0["want_digest"], r0["want_digest"]])
            self.assertEqual(v["text"].count("rowpair feats:"), 2, v["text"])
            self.assertIn(f"rowpair feats: data_form=rank0_bcast src=0 rank={r} call=1 N=12 ", v["text"])
            self.assertIn(f"rank={r} call=2 N=12 ", v["text"])
        self.assertEqual(len(r0["inner_calls"]), 2)
        self.assertEqual(r1["inner_calls"], [])

    def test_rank0_out_of_memory_is_reraised_as_itself_on_rank0_and_named_on_the_others(self):
        allv = _mp(2, _entry_bcast, "rank0_ooms", run_timeout_s=180)
        r0, r1 = allv
        self.assertEqual(r0["raised_type"], "OutOfMemoryError", r0)
        self.assertIn("CUDA out of memory", r0["raised"])
        self.assertEqual(r1["raised_type"], "RowpairRefused", r1)
        self.assertIn("refused: feats_rank0_failed: OutOfMemoryError: CUDA out of memory", r1["raised"])
        self.assertEqual(r1["inner_calls"], [])

    def test_rank0_featurisation_error_reaches_every_rank_and_no_rank_waits(self):
        # A rank left waiting would make the run time out.
        allv = _mp(2, _entry_bcast, "rank0_raises", run_timeout_s=180)
        for v in allv:
            self.assertIsNotNone(v["raised"], v)
            self.assertIn("refused: feats_rank0_failed: ValueError: no CCD entry for ligand ZZZ", v["raised"])
        self.assertEqual(allv[0]["cause"], "ValueError")
        self.assertIsNone(allv[1]["cause"])
        self.assertEqual(allv[1]["inner_calls"], [])

    def test_a_leaf_corrupted_on_rank1_refuses_on_every_rank(self):
        allv = _mp(2, _entry_bcast, "corrupt_rank1", run_timeout_s=180)
        for v in allv:
            self.assertIsNotNone(v["raised"], v)
            self.assertIn("refused: feats_ranks_differ: input features differ across ranks (rank ", v["raised"])

    def test_a_featuriser_returning_no_pair_is_rank0s_failure_by_name(self):
        allv = _mp(2, _entry_bcast, "not_a_pair", run_timeout_s=180)
        for v in allv:
            self.assertIsNotNone(v["raised"], v)
            self.assertIn("refused: feats_rank0_failed: ValueError: ", v["raised"])
        self.assertEqual(allv[1]["inner_calls"], [])


SEED_PRINTER = [sys.executable, "-c", "import os; print('seed', os.environ.get('PYTHONHASHSEED'), flush=True)"]


def _launch_seed_printer(P: int, env: dict):
    """Run rowpair.launch with each rank printing its PYTHONHASHSEED.

    Returns (seeds, stderr).
    """
    real = RL.run_rank_processes
    box = {}

    def ranks_print_their_seed(n_gpu, argv, **kw):
        box["recs"] = real(
            n_gpu,
            SEED_PRINTER,
            **{**kw, "cpu_ok": True, "isolate_devices": False, "log_dir": tempfile.mkdtemp(prefix="feats_seed_")},
        )
        return box["recs"]

    argv = [
        "--variant", "fast", "--mode", "big", "--n_gpu", str(P), "--input", "x.json", "--out_dir", "o", "--seeds", "1",
    ]
    err = io.StringIO()
    with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(
        RL, "run_rank_processes", ranks_print_their_seed
    ), mock.patch.object(rowpair, "refuse_unless_visible", lambda P, visible=None: P), contextlib.redirect_stderr(err):
        rc = rowpair.launch(argv, "big", P, stream=io.StringIO())
    assert rc == 0, box
    seeds = []
    for rec in box["recs"]:
        with open(rec["log"], encoding="utf-8", errors="replace") as fh:
            m = re.search(r"^seed (\S+)$", fh.read(), re.M)
        seeds.append(m.group(1) if m else None)
    return seeds, err.getvalue()


def _env_without_rank_words() -> dict:
    return {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("ROWPAIR_") and k not in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "PYTHONHASHSEED")
    }


class OneHashSeedForAllRanks(unittest.TestCase):
    def test_an_inherited_hash_seed_reaches_every_rank(self):
        seeds, err = _launch_seed_printer(2, {**_env_without_rank_words(), "PYTHONHASHSEED": "123"})
        self.assertEqual(seeds, ["123", "123"])
        self.assertIn("[esmfold2-opt] RANKENV hashseed=123 source=inherited ranks=2", err)

    def test_ranks_get_one_hash_seed_when_none_is_named(self):
        seeds, err = _launch_seed_printer(2, _env_without_rank_words())
        self.assertEqual(seeds, [RK.HASHSEED_DEFAULT, RK.HASHSEED_DEFAULT])
        self.assertEqual(RK.HASHSEED_DEFAULT, "0")
        self.assertIn(f"[esmfold2-opt] RANKENV hashseed={RK.HASHSEED_DEFAULT} source=default ranks=2", err)


if __name__ == "__main__":
    unittest.main()
