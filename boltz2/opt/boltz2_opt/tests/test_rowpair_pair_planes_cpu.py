"""CPU tests that `_pair_planes_to_host` moves only selected pair features to the host."""

import os
import re

import pytest

torch = pytest.importorskip("torch")

from .. import rowpair


class OnDevice:
    """Fake GPU tensor that records moves to the host."""

    def __init__(self, t, moves, name):
        self.t, self.moves, self.name = t, moves, name
        self.is_cuda = True

    def dim(self):
        return self.t.dim()

    @property
    def shape(self):
        return self.t.shape

    def detach(self):
        return self

    def to(self, *a, **k):
        self.moves.append(self.name)
        return self.t


def _feats(N, moves, S=4, T=2):
    dev = lambda name, *shape, dtype=torch.float32: OnDevice(torch.zeros(*shape, dtype=dtype), moves, name)  # noqa: E731
    return {
        "token_pad_mask": torch.ones(1, N),
        "res_type": dev("res_type", 1, N, 33),
        "profile": dev("profile", 1, N, 33),
        "msa": dev("msa", 1, S, N, 33),
        "template_restype": dev("template_restype", 1, T, N, 33),
        "deletion_mean": dev("deletion_mean", 1, N),
        "template_cb": dev("template_cb", 1, T, N, 3),
        "token_bonds": dev("token_bonds", 1, N, N, 1),
        "type_bonds": dev("type_bonds", 1, N, N, dtype=torch.int64),
        "contact_conditioning": dev("contact_conditioning", 1, N, N, 6),
        "contact_threshold": dev("contact_threshold", 1, N, N),
        "disto_target": dev("disto_target", 1, N, N, 1, 64),
        "mystery_pair": dev("mystery_pair", 1, N, N, 2),
    }


@pytest.mark.parametrize("N", [33, 34, 6])
def test_only_the_named_pair_planes_leave_the_device(N):
    moves = []
    feats = _feats(N, moves)
    before = dict(feats)
    rowpair._STATE["pair_shaped_on_device"] = set()
    rowpair._STATE["parked_unread"] = set()
    c0 = int(rowpair._STATE["calls"]["pair_planes_to_host"])
    host = rowpair._pair_planes_to_host(feats)
    assert set(host) == set(rowpair.PAIR_PLANES) and sorted(moves) == sorted(
        set(rowpair.PAIR_PLANES) | set(rowpair.PARK_UNREAD)
    ), moves
    for k in rowpair.PAIR_PLANES:
        assert isinstance(feats[k], torch.Tensor) and not feats[k].is_cuda and host[k] is feats[k], k
    assert rowpair.PARK_UNREAD == ("disto_target",)
    for k in rowpair.PARK_UNREAD:
        assert (
            isinstance(feats[k], torch.Tensor)
            and not feats[k].is_cuda
            and k not in host
            and tuple(feats[k].shape) == (1, N, N, 1, 64)
        ), k
    for k in ("res_type", "profile", "msa", "template_restype", "deletion_mean", "template_cb", "mystery_pair"):
        assert feats[k] is before[k] and feats[k].is_cuda, f"{k} must stay on the device (the model reads it there)"
    assert int(rowpair._STATE["calls"]["pair_planes_to_host"]) == c0 + len(rowpair.PAIR_PLANES) + len(
        rowpair.PARK_UNREAD
    )
    named = rowpair._STATE["pair_shaped_on_device"]
    assert (
        "mystery_pair" in named
        and not (named & (set(rowpair.PAIR_PLANES) | set(rowpair.PARK_UNREAD)))
        and rowpair._STATE["parked_unread"] == {"disto_target"}
    )
    if N == 33:
        assert {"res_type", "profile", "msa", "template_restype"} <= named, (
            "at N = 33 the one-hot features are pair-shaped: they must be listed but not moved"
        )
    if N == 34:
        assert named == {"mystery_pair"}
    rep_ = rowpair.report()
    assert (
        rep_["parked_unread"] == ["disto_target"]
        and "mystery_pair" in rep_["pair_shaped_on_device"]
        and "offloaded_planes" not in rep_
    )


def test_host_planes_already_on_the_host_are_kept_as_is():
    N = 33
    feats = {
        "token_pad_mask": torch.ones(1, N),
        "res_type": torch.zeros(1, N, 33),
        "token_bonds": torch.zeros(1, N, N, 1),
        "type_bonds": torch.zeros(1, N, N, dtype=torch.int64),
    }
    ids = {k: id(v) for k, v in feats.items()}
    host = rowpair._pair_planes_to_host(feats)
    assert set(host) == {"token_bonds", "type_bonds"} and all(id(feats[k]) == ids[k] for k in feats), (
        "CPU tensors: nothing copied, nothing moved"
    )


def test_the_pair_plane_offload_is_a_statement_of_the_n_gpu_gt_1_line_only():
    src = open(os.path.join(os.path.dirname(rowpair.__file__), "rowpair.py")).read()
    calls = [m.start() for m in re.finditer(r"_pair_planes_to_host\(", src)]
    defs = [m.start() for m in re.finditer(r"def _pair_planes_to_host\(", src)]
    assert len(defs) == 1 and len(calls) == 2, "one definition, one call site"
    call = [c for c in calls if c - 4 != defs[0]][0]
    enclosing = re.findall(r"^def (\w+)\(", src[:call], re.M)[-1]
    assert enclosing == "_trunk_sharded"
    for other in (
        "worker.py",
        "stack.py",
        "big.py",
        "pairblock.py",
        "transition.py",
        "rowpair_heads.py",
        "rowpair_msa.py",
    ):
        p = os.path.join(os.path.dirname(rowpair.__file__), other)
        assert "_pair_planes_to_host" not in open(p).read(), other
    os.environ.pop(rowpair.ENV_P, None)
    if not rowpair._STATE["installed"]:
        with pytest.raises(rowpair.Refused):
            rowpair.apply()
