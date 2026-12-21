"""Test that `tuner_guard` makes ChunkSizeTuner re-tune, not raise, when z changes rank."""

import inspect

import pytest

torch = pytest.importorskip("torch")


def test_two_token_counts_in_one_process_re_tune_instead_of_raising():
    cu = pytest.importorskip("openfold3.core.utils.chunk_utils")
    from openfold3_opt.cells import tuner_guard

    def block(s, z, chunk_size=None, **kw):
        return s + 0, z + 0

    st = tuner_guard.install({tuner_guard.ENV: "1"})
    assert st["state"] == "on" and getattr(cu.ChunkSizeTuner._compare_arg_caches, "_of3opt_tuner_guard", False)
    tuner = cu.ChunkSizeTuner()
    params = inspect.signature(tuner.tune_chunk_size).parameters

    def tune(s, z):
        kw = {"min_chunk_size": 4} if "min_chunk_size" in params else {"max_chunk_size": 16}
        return tuner.tune_chunk_size(representative_fn=block, args=(s.clone(), z.clone()), **kw)

    s400, z400 = torch.zeros(5, 40, 8), torch.zeros(5, 40, 40, 4)
    s800, z800 = torch.zeros(1, 80, 8), torch.zeros(1, 1, 80, 80, 4)
    n0 = sum(st["resets"].values())
    assert isinstance(tune(s400, z400), int)
    rec400 = tuner.cached_arg_data
    assert isinstance(tune(s800, z800), int) and tuner.cached_arg_data != rec400
    assert isinstance(tune(s400, z400), int) and tuner.cached_arg_data == rec400
    assert isinstance(tune(s400, z400), int)
    resets = sum(st["resets"].values()) - n0
    # Two cache resets if upstream's comparison raises on a rank change, otherwise none.
    assert resets in (0, 2), st["resets"]
