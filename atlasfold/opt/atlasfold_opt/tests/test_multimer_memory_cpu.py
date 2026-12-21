"""CPU tests that streamed multimer PAE and chunked Transition match upstream."""

import importlib, os
import torch


def _eq(a, b):
    if a.is_floating_point():
        return torch.equal(torch.nan_to_num(a, nan=-7.0), torch.nan_to_num(b, nan=-7.0))
    return torch.equal(a, b)


def _multimer_case(L=22, N=3, B=1, asym=None):
    from atlasfold.model.network.confidence_head import ConfidenceHead_Multimer

    torch.manual_seed(0)
    head = ConfidenceHead_Multimer(channel_s=384, channel_z=128, num_blocks=1).eval()
    for p in head.parameters():
        torch.nn.init.normal_(p, std=0.05)
    asym = torch.tensor([asym or ([0] * 9 + [1] * 8 + [2] * 5)] * B)
    batch = {
        "aatype": torch.nn.functional.one_hot(torch.randint(0, 21, (B, L)), 21).float(),
        "seq_mask": torch.ones(B, L, dtype=torch.bool),
        "pseudo_beta": torch.randint(0, 5, (B, L)),
        "asym_id": asym,
    }
    batch["seq_mask"][:, -2:] = False
    s = torch.randn(B, L, 384)
    z = torch.randn(B, L, L, 128)
    x = torch.randn(B, N, L, 14, 3) * 6
    return head, batch, s, z, x


def _consume(out, batch, CM):
    """Compute confidence metrics as in model_multimer.inference L393-425."""
    mask = batch["seq_mask"].unsqueeze(1)
    r = {"plddt": CM.compute_plddt(**out["plddt"], mask=mask), "pde": CM.compute_pde(**out["pde"], mask=mask)}
    pae_logits = out["pae"]["logits"]
    centers = out["pae"]["bin_centers"]
    probs = torch.softmax(pae_logits, dim=-1)
    r["pae"] = CM.compute_pae_from_probs(probs, centers, mask)
    r["ptm"] = CM.compute_ptm_from_probs(probs, centers, mask)
    r["iptm"] = CM.compute_iptm_from_probs(probs, centers, batch["asym_id"], mask)
    r["chain_ptm"], r["interface_iptm"] = CM.compute_chain_tm_scores_from_probs(probs, centers, batch["asym_id"], mask)
    r["exp"] = out["experimentally_resolved"]["logits"]
    return r


def test_pae_stream_m_equals_stock_cpu():
    from atlasfold.model.network import confidence_head as CH
    from atlasfold.model.utils import confidence_metrics as CM

    head, batch, s, z, x = _multimer_case()
    with torch.no_grad():
        ref = _consume(head(batch, s, z, x, "torch"), batch, CM)
        from atlasfold_opt.hooks import pae_multimer as P

        ins = P.install("exact", "atlasfold-opt", {})
        try:
            assert ins.applied
            out = head(batch, s, z, x, "torch")
            assert type(out["pae"]["logits"]).__name__ == "StreamedM"
            got = _consume(out, batch, CM)
            line = ins.lines[0]()
        finally:
            ins.facts["restore"]()
    assert "served=1" in line, line
    for k in ref:
        assert _eq(ref[k], got[k]), (k, float((torch.nan_to_num(ref[k]) - torch.nan_to_num(got[k])).abs().max()))
    assert ref["interface_iptm"].shape == got["interface_iptm"].shape == (1, 3, 3, 3) and ref["chain_ptm"].shape == (
        1,
        3,
        3,
    )


def test_pae_stream_m_single_sample_and_stock_restored():
    from atlasfold.model.network import confidence_head as CH
    from atlasfold.model.utils import confidence_metrics as CM

    head, batch, s, z, x = _multimer_case(L=22, N=1)
    before = CH.ConfidenceHead_Multimer.forward
    with torch.no_grad():
        ref = _consume(head(batch, s, z, x, "torch"), batch, CM)
        from atlasfold_opt.hooks import pae_multimer as P

        ins = P.install("exact", "atlasfold-opt", {})
        try:
            got = _consume(head(batch, s, z, x, "torch"), batch, CM)
        finally:
            ins.facts["restore"]()
        assert CH.ConfidenceHead_Multimer.forward is before
        again = _consume(head(batch, s, z, x, "torch"), batch, CM)
    for k in ref:
        assert _eq(ref[k], got[k]) and _eq(ref[k], again[k]), k


def test_conf_transition_chunk_equals_unchunked_cpu():
    """Check chunked Transition against upstream.

    With several threads, CPU matmul results can depend on the row count.
    """
    from atlasfold.model.network.primitives.transition import Transition

    os.environ["AFO_TRANSITION_CHUNK_MIB"] = "0"  # Chunk every pair input into single rows.
    from atlasfold_opt.hooks import transition_chunk as T

    torch.manual_seed(1)
    tr = Transition(128, 2).eval()
    for p in tr.parameters():
        torch.nn.init.normal_(p, std=0.05)
    x = torch.randn(1, 19, 19, 128)
    threads = torch.get_num_threads()
    with torch.no_grad():
        ins = T.install("exact", "atlasfold-opt", {})
        try:
            assert ins.applied
            T._IN_HEAD.depth = 1
            got_mt = tr(x)
            T._IN_HEAD.depth = 0
            stock_tr = T.__dict__.get("stock_tr") or type(tr).forward.__wrapped_stock__
            for i in range(x.shape[1]):
                blk = stock_tr(tr, x[:, i : i + 1])
                assert torch.equal(blk, got_mt[:, i : i + 1]), (i, float((blk - got_mt[:, i : i + 1]).abs().max()))
            # Compare whole and row-chunked outputs with one intra-op thread.
            torch.set_num_threads(1)
            outside = tr(x)
            ref = stock_tr(tr, x)
            T._IN_HEAD.depth = 1
            got = tr(x)
            T._IN_HEAD.depth = 0
            line = ins.lines[0]()
            ok = ins.gates[0]().ok
        finally:
            torch.set_num_threads(threads)
            T._IN_HEAD.depth = 0
            ins.facts["restore"]()
            os.environ.pop("AFO_TRANSITION_CHUNK_MIB", None)
    assert torch.equal(ref, outside)
    assert (ref - got).abs().max() <= 1e-5 * ref.abs().max()  # Some CPUs round chunked matmuls slightly differently.
    assert "served=2" in line and "chunks=19" in line and "outside_conf_head" in line and ok, line


def test_conf_transition_chunk_rows_arithmetic():
    from atlasfold_opt.hooks.transition_chunk import chunk_rows

    assert chunk_rows(3072, 1, 512, 4, 512 << 20) == 85
    assert chunk_rows(2048, 1, 512, 4, 512 << 20) == 128 and chunk_rows(100, 1, 512, 4, 512 << 20) == 100


def test_pae_stream_m_slot_blocks_five_samples_odd_chains_cpu():
    from atlasfold.model.utils import confidence_metrics as CM

    head, batch, s, z, x = _multimer_case(L=24, N=5, asym=[0] * 7 + [1] * 11 + [2] * 6)
    with torch.no_grad():
        ref = _consume(head(batch, s, z, x, "torch"), batch, CM)
        from atlasfold_opt.hooks import pae_multimer as P

        ins = P.install("exact", "atlasfold-opt", {})
        try:
            got = _consume(head(batch, s, z, x, "torch"), batch, CM)
        finally:
            ins.facts["restore"]()
    for k in ref:
        assert _eq(ref[k], got[k]), k
    assert got["chain_ptm"].shape == (1, 5, 3) and got["interface_iptm"].shape == (1, 5, 3, 3)


def test_pair_transition_chunk_equals_stock_cpu():
    from atlasfold.model.network.primitives.transition import Transition

    os.environ["AFO_TRANSITION_CHUNK_MIB"] = "0"
    from atlasfold_opt.hooks import transition_chunk as T

    torch.manual_seed(2)
    tr = Transition(128, 4).eval()
    for p in tr.parameters():
        torch.nn.init.normal_(p, std=0.05)
    x = torch.randn(1, 17, 17, 128)
    threads = torch.get_num_threads()
    with torch.no_grad():
        ins_c = T.install("exact", "atlasfold-opt", {})
        ins_p = T.install_pair("exact", "atlasfold-opt", {})
        try:
            assert ins_c.applied and ins_p.applied
            stock_tr = T._STATE["stock"]
            got_mt = tr(x)
            for i in range(x.shape[1]):
                assert torch.equal(stock_tr(tr, x[:, i : i + 1]), got_mt[:, i : i + 1]), i
            torch.set_num_threads(1)
            ref = stock_tr(tr, x)
            got = tr(x)
            os.environ["AFO_PAIR_TRANSITION_CHUNK"] = "0"
            off = tr(x)
            os.environ.pop("AFO_PAIR_TRANSITION_CHUNK")
            line_p = ins_p.lines[0]()
            line_c = ins_c.lines[0]()
            ok = ins_p.gates[0]().ok
        finally:
            torch.set_num_threads(threads)
            ins_p.facts["restore"]()
            ins_c.facts["restore"]()
            os.environ.pop("AFO_TRANSITION_CHUNK_MIB", None)
            os.environ.pop("AFO_PAIR_TRANSITION_CHUNK", None)
    assert not hasattr(Transition.forward, "__wrapped_stock__")
    assert (ref - got).abs().max() <= 1e-5 * ref.abs().max() and torch.equal(ref, off)
    assert "served=2" in line_p and "chunks=17" in line_p and "disabled:1" in line_p and ok, line_p
    assert "outside_conf_head:1" in line_c and "served=0" in line_c, line_c


def test_pair_transition_chunk_rows_arithmetic_trunk():
    from atlasfold_opt.hooks.transition_chunk import chunk_rows

    assert chunk_rows(4096, 1, 1024, 2, 512 << 20) == 64
    assert chunk_rows(2048, 1, 1024, 2, 512 << 20) == 128 and chunk_rows(3072, 1, 1024, 2, 512 << 20) == 85
    assert chunk_rows(4096, 1, 512, 4, 512 << 20) == 64


def test_pair_transition_chunk_off_switch_installs_and_counts_disabled():
    from atlasfold.model.network.primitives.transition import Transition

    os.environ["AFO_TRANSITION_CHUNK_MIB"] = "0"
    os.environ["AFO_PAIR_TRANSITION_CHUNK"] = "0"
    from atlasfold_opt.hooks import transition_chunk as T
    from atlasfold_opt.tests.test_pair_fused_cpu import _randomize

    torch.manual_seed(3)
    tr = _randomize(Transition(128, 4))
    x = torch.randn(1, 9, 9, 128)
    with torch.no_grad():
        ins = T.install_pair("exact", "atlasfold-opt", {})
        try:
            assert ins.applied
            ref = T._STATE["stock"](tr, x)
            got = tr(x)
            line = ins.lines[0]()
            ok = ins.gates[0]().ok
        finally:
            ins.facts["restore"]()
            os.environ.pop("AFO_TRANSITION_CHUNK_MIB", None)
            os.environ.pop("AFO_PAIR_TRANSITION_CHUNK", None)
    assert torch.equal(ref, got) and "served=0" in line and "disabled:1" in line and ok, line
