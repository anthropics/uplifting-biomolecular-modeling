"""Test the kit's template embedder under xfold.of3.OF3.

It embeds all-empty template slots as gap residues, as OpenFold3 does (the reference fork's patch 04).
"""

import os
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("einops")
pytest.importorskip("triton")


def _triton_import_stub():
    """Stub out Triton's autotune and heuristics when no GPU is available.

    Autotune probes the driver at import time.
    """
    if torch.cuda.is_available():
        return "real"
    import triton

    triton.autotune = lambda *a, **kw: (lambda fn: fn)
    triton.heuristics = lambda *a, **kw: (lambda fn: fn)
    return "autotune_noop"


TRITON = _triton_import_stub()

HERE = os.path.dirname(os.path.abspath(__file__))
HOME = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
KIT = os.path.join(HOME, "opt", "forward", "af3t", "af3_torch")
if KIT not in sys.path:
    sys.path.insert(0, KIT)

from xfold import features, of3  # noqa: E402
from xfold.constants import residue_names  # noqa: E402
from xfold.nn import template as TPL  # noqa: E402

N = 24  # Tokens: two chains of 12.
A = 24
C_PAIR = 128
GAP_IDX = 21


@pytest.fixture(scope="module")
def mods():
    torch.manual_seed(0)
    torch.set_num_threads(1)
    single = TPL.SingleTemplateEmbedding()
    full = TPL.TemplateEmbedding(pair_channel=C_PAIR)
    for m in (single, full):
        m.eval()
        for prm in m.parameters():
            with torch.no_grad():
                prm.copy_(torch.randn_like(prm) * 0.1)
    g = torch.Generator().manual_seed(1)
    asym = torch.tensor([1] * (N // 2) + [2] * (N - N // 2))
    return dict(
        single=single,
        full=full,
        query=torch.randn(N, N, C_PAIR, generator=g),
        multichain_mask_2d=(asym[:, None] == asym[None, :]).to(torch.float32),
        padding_mask_2d=torch.ones(N, N),
        live_pos=torch.randn(N, A, 3, generator=g) * 5.0,
        live_aatype=torch.randint(0, 20, (N,), generator=g).to(torch.int32),
    )


def _slot(aatype, atoms_present, pos=None):
    """Build a template slot from cloned tensors, since construct_input scales atom_positions in place."""
    mask = atoms_present.clone().to(torch.bool)
    positions = (pos.clone() if pos is not None else torch.zeros(N, A, 3)) * mask[..., None]
    return dict(aatype=aatype.clone().to(torch.int32), atom_positions=positions, atom_mask=mask)


def _templates(slots):
    return features.Templates(
        aatype=torch.stack([s["aatype"] for s in slots]),
        atom_positions=torch.stack([s["atom_positions"] for s in slots]),
        atom_mask=torch.stack([s["atom_mask"] for s in slots]),
    )


def _empty(aatype_value=0):
    return _slot(torch.full((N,), aatype_value, dtype=torch.int32), torch.zeros(N, A, dtype=torch.bool))


def _live(mods, aatype=None):
    present = torch.zeros(N, A, dtype=torch.bool)
    present[:, :5] = True
    return _slot(mods["live_aatype"] if aatype is None else aatype, present, mods["live_pos"])


def _construct(mods, slot):
    with torch.no_grad():
        return mods["single"].construct_input(mods["query"].clone(), _templates([slot])[0], mods["multichain_mask_2d"])


def _embed(mods, slots):
    with torch.no_grad():
        return mods["full"](
            mods["query"].clone(), _templates(slots), mods["padding_mask_2d"], mods["multichain_mask_2d"]
        )


def test_gap_index_is_the_polymer_one_hot_gap_class():
    assert residue_names.PROTEIN_TYPES_ONE_LETTER_WITH_UNKNOWN_AND_GAP.index('-') == GAP_IDX
    assert residue_names.POLYMER_TYPES_WITH_UNKNOWN_AND_GAP[GAP_IDX] == residue_names.GAP
    assert residue_names.POLYMER_TYPES_WITH_UNKNOWN_AND_GAP[0] == "ALA"
    assert residue_names.POLYMER_TYPES_NUM_WITH_UNKNOWN_AND_GAP == 31


def test_restype_helper_whole_slot_predicate(monkeypatch):
    aatype = torch.randint(0, 31, (N,), generator=torch.Generator().manual_seed(2)).to(torch.int32)
    empty = torch.zeros(N, A, dtype=torch.bool)
    one_atom = empty.clone()
    one_atom[7, 3] = True
    monkeypatch.setattr(of3, "OF3", True)
    got = TPL.template_restype_for_one_hot(aatype, empty)
    assert got.dtype == aatype.dtype and got.shape == aatype.shape and bool((got == GAP_IDX).all())
    assert torch.equal(TPL.template_restype_for_one_hot(aatype, one_atom), aatype)
    assert torch.equal(TPL.template_restype_for_one_hot(aatype, empty.to(torch.float32)), got)
    got64 = TPL.template_restype_for_one_hot(aatype.to(torch.int64), empty)
    assert got64.dtype == torch.int64 and torch.equal(got64, got.to(torch.int64))
    monkeypatch.setattr(of3, "OF3", False)
    assert torch.equal(TPL.template_restype_for_one_hot(aatype, empty), aatype)


def test_construct_input_embeds_gap_for_an_empty_slot(mods, monkeypatch):
    monkeypatch.setattr(of3, "OF3", True)
    padded = _construct(mods, _empty(0))
    explicit_gap = _construct(mods, _empty(GAP_IDX))
    assert torch.equal(padded, explicit_gap)
    monkeypatch.setattr(of3, "OF3", False)
    ala = _construct(mods, _empty(0))
    assert torch.equal(_construct(mods, _empty(GAP_IDX)), explicit_gap)
    assert not torch.allclose(ala, explicit_gap) and not torch.allclose(padded, ala)
    assert torch.isfinite(padded).all() and padded.shape == (N, N, mods["single"].num_channels)


def test_a_slot_with_atoms_keeps_its_restypes(mods, monkeypatch):
    zeros = torch.zeros(N, dtype=torch.int32)
    monkeypatch.setattr(of3, "OF3", True)
    on = _construct(mods, _live(mods, zeros))
    on_rand = _construct(mods, _live(mods))
    monkeypatch.setattr(of3, "OF3", False)
    off = _construct(mods, _live(mods, zeros))
    off_rand = _construct(mods, _live(mods))
    assert torch.equal(on, off) and torch.equal(on_rand, off_rand)
    partial = torch.zeros(N, A, dtype=torch.bool)
    partial[3, 1] = True
    monkeypatch.setattr(of3, "OF3", True)
    p_on = _construct(mods, _slot(zeros, partial, mods["live_pos"]))
    monkeypatch.setattr(of3, "OF3", False)
    assert torch.equal(p_on, _construct(mods, _slot(zeros, partial, mods["live_pos"])))


def _stray(aatype_value=0):
    present = torch.zeros(N, A, dtype=torch.bool)
    present[5, 10] = True
    return _slot(torch.full((N,), aatype_value, dtype=torch.int32), present)


def test_template_embedding_over_a_partially_empty_stack(mods, monkeypatch):
    stack = lambda mk: [_live(mods), mk(), _live(mods, torch.flip(mods["live_aatype"], [0])), mk()]
    monkeypatch.setattr(of3, "OF3", True)
    out = _embed(mods, stack(lambda: _empty(0)))
    assert out.shape == (N, N, C_PAIR) and torch.isfinite(out).all()
    assert torch.equal(out, _embed(mods, stack(lambda: _empty(GAP_IDX))))
    assert torch.equal(_embed(mods, stack(lambda: _stray(GAP_IDX))), out)
    assert not torch.allclose(out, _embed(mods, stack(lambda: _stray(0))))
    monkeypatch.setattr(of3, "OF3", False)
    af3 = _embed(mods, stack(lambda: _empty(0)))
    assert torch.equal(af3, _embed(mods, stack(lambda: _stray(0)))) and not torch.allclose(
        af3, _embed(mods, stack(lambda: _empty(GAP_IDX)))
    )
