"""Compare row-sharded template embedding with upstream OpenFold3, using CPU threads as ranks."""

import pytest

from openfold3_opt.tests.test_tp_rowpair_msa_cpu import (
    HAVE_CORE,
    HAVE_OF3,
    HAVE_TORCH,
    CHUNK,
    KW,
    N_TOK,
    P_CASES,
    PAIRSTACK_MODES,
    TOL32,
    PairGuard,
    arch_config,
    diff,
    dims,
    layout,
    randomise_,
    run,
    use_pairstack,
)

if HAVE_TORCH:
    import torch

needs_stack = pytest.mark.skipif(
    not (HAVE_TORCH and HAVE_OF3 and HAVE_CORE),
    reason="needs torch + openfold3 0.4.1 + opt_core>=0.5.10 (rowpair.template)",
)


def build_template_embedder(seed=0):
    from openfold3.core.model.latent.template_module import TemplateEmbedderAllAtom

    te = randomise_(TemplateEmbedderAllAtom(arch_config().template), seed + 2)
    te.template_pair_stack.tune_chunk_size = False
    te.template_pair_stack.chunk_size_tuner = None
    return te


def token_batch(N, seed, n_templ, real_slots=(), lazy=False):
    g = torch.Generator().manual_seed(seed)
    n1, n2 = N // 3, 2 * (N // 3)
    asym = torch.cat([torch.full((n1,), 1), torch.full((n2 - n1,), 2), torch.full((N - n2,), 3)]).float()
    token_mask = torch.ones(N)
    token_mask[n1 - 1] = 0.0
    b = {
        "asym_id": asym,
        "token_mask": token_mask,
        "template_restype": torch.nn.functional.one_hot(torch.full((n_templ, N), 31), 32).int(),
        "template_pseudo_beta_mask": torch.zeros(n_templ, N),
        "template_backbone_frame_mask": torch.zeros(n_templ, N),
    }
    if lazy:
        b["template_distogram"] = torch.zeros(n_templ, 1, 1, 39)
        b["template_unit_vector"] = torch.zeros(n_templ, 1, 1, 3)
        b["_lazy_template_pair"] = torch.ones(1)
    else:
        b["template_distogram"] = torch.zeros(n_templ, N, N, 39)
        b["template_unit_vector"] = torch.zeros(n_templ, N, N, 3)
        for t in real_slots:
            b["template_pseudo_beta_mask"][t] = (torch.rand(N, generator=g) > 0.3).float()
            b["template_backbone_frame_mask"][t] = (torch.rand(N, generator=g) > 0.3).float()
            b["template_restype"][t] = torch.nn.functional.one_hot(torch.randint(0, 32, (N,), generator=g), 32).int()
            b["template_distogram"][t] = torch.nn.functional.one_hot(
                torch.randint(0, 39, (N, N), generator=g), 39
            ).float()
            b["template_unit_vector"][t] = torch.randn(N, N, 3, generator=g)
    return {k: v.unsqueeze(0) for k, v in b.items()}


def dense_of(batch_lazy, N):
    b = {k: v for k, v in batch_lazy.items() if k != "_lazy_template_pair"}
    for k in ("template_distogram", "template_unit_vector"):
        T, F = int(b[k].shape[1]), int(b[k].shape[-1])
        b[k] = torch.zeros(1, T, N, N, F, dtype=b[k].dtype)
    return b


CASES = {
    "two_real_slots": dict(n_templ=2, real_slots=(0, 1)),
    "four_dummies_dense": dict(n_templ=4),
    "four_dummies_lazy": dict(n_templ=4, lazy=True),
}


@needs_stack
@pytest.mark.parametrize("pairstack", PAIRSTACK_MODES)
@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("P", P_CASES)
def test_template_embedder_vs_stock(P, case, pairstack, monkeypatch):
    from openfold3_opt.tp_rowpair import template as TEMPL

    monkeypatch.setenv("ROWPAIR_VERBOSE", "0")
    use_pairstack(monkeypatch, pairstack)
    te = build_template_embedder()
    N = N_TOK
    batch = token_batch(N, 11, **CASES[case])
    ref_batch = dense_of(batch, N) if CASES[case].get("lazy") else batch
    g = torch.Generator().manual_seed(5)
    z0 = torch.randn(1, N, N, dims()[1], generator=g) * 0.5
    token_mask = batch["token_mask"]
    pair_mask = token_mask[..., None] * token_mask[..., None, :]
    with torch.no_grad():
        t_ref = z0 + te(
            batch=ref_batch,
            z=z0.clone(),
            pair_mask=pair_mask,
            chunk_size=CHUNK,
            _mask_trans=True,
            inplace_safe=True,
            **KW,
        )

    def rank_fn(rank, P_):
        from opt_core.mem.rowpair.evidence import schedule

        lay = layout(N, P_, rank)
        z_loc = z0[:, lay.r0 : lay.r1].clone().contiguous()
        pm_loc = pair_mask[:, lay.r0 : lay.r1].contiguous()
        with torch.no_grad(), PairGuard(N, int(z0.shape[-1])) as guard:
            out = TEMPL.template_embedder_add_rows_(
                te,
                batch,
                z_loc,
                pm_loc,
                lay,
                census_tag="cycle0",
                chunk_size=CHUNK,
                _mask_trans=True,
                inplace_safe=True,
                **KW,
            )
        sched = schedule()  # `schedule()` state is process-global and shared by rank threads.
        return {
            "rank": rank,
            "z": diff(out, t_ref[:, lay.r0 : lay.r1]),
            "same_object": out is z_loc,
            "pair_guard_hits": guard.hits if pairstack == "sharded" else [],
            "templ_groups": sched.get("templ_groups"),
            "templ_event": sched.get("templ_event"),
            "templ_mode": sched.get("templ_mode"),
        }

    for r in run(P, rank_fn):
        print(
            P, case, pairstack, r["rank"], r["z"], "groups", r["templ_groups"], "mode", r["templ_mode"],
            "event", r["templ_event"],
        )
        assert r["z"]["max_abs_diff"] <= TOL32 and r["same_object"], (P, case, r)
        assert not r["pair_guard_hits"], (r["rank"], r["pair_guard_hits"][:3])
        if case.startswith("four_dummies"):
            assert r["templ_groups"] == "0+1+2+3", r
            assert r["templ_event"] is None, r
        if case == "two_real_slots":
            assert r["templ_groups"] == "0/1", r
        if case == "four_dummies_lazy":
            assert r["templ_mode"] == "lazy_dummy", r


@needs_stack
def test_lazy_rows_for_a_real_slot_refuse_by_name(monkeypatch):
    """Check that a lazy batch with a real template but no coordinates is rejected."""
    from opt_core.mem.rowpair import RowpairRefused
    from openfold3_opt.tp_rowpair import template as TEMPL

    monkeypatch.setenv("ROWPAIR_VERBOSE", "0")
    N = 24
    batch = token_batch(N, 3, n_templ=2, lazy=True)
    batch["template_pseudo_beta_mask"][0, 1, :5] = 1.0

    def rank_fn(rank, P_):
        lay = layout(N, P_, rank)
        try:
            TEMPL.template_rows(batch, lay)
        except RowpairRefused as e:
            return str(e)
        return "no refusal"

    msgs = run(2, rank_fn)
    assert all("are real templates" in m for m in msgs), msgs
