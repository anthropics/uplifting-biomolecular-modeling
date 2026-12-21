#!/usr/bin/env python
"""CPU test of predict() batch capping and the int32 index bound check."""

import os, sys, io, contextlib, numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chrombpnet_k1.forward as F


class FakeModel:
    tile = "test"
    head = "serial"
    counts_mode = "exact"
    seen = []

    def __call__(self, x):
        FakeModel.seen.append(int(x.shape[0]))
        return torch.zeros((x.shape[0], F.OUTPUT_LEN), dtype=torch.float32), torch.zeros(
            (x.shape[0], 1), dtype=torch.float32
        )


torch.Tensor.cuda = lambda self, *a, **k: self
torch.cuda.synchronize = lambda *a, **k: None
torch.cuda.get_device_name = lambda i=0: "cpu-test"
torch.backends.cudnn.version = lambda: 0
cases = 0
X = np.zeros((2100, F.INPUT_LEN, 4), np.int8)
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    lg, lc, st = F.predict(FakeModel(), X, batch_size=4096)
assert (
    st["forward_calls"] == 3
    and st["batch_size"] == 1024
    and st["batch_size_requested"] == 4096
    and st["batch_cap"]
    and max(FakeModel.seen) == 1024
), st
assert "too large for the custom kernels" in buf.getvalue() and lg.shape == (2100, F.OUTPUT_LEN), buf.getvalue()[:200]
cases += 1
FakeModel.seen.clear()
buf2 = io.StringIO()
with contextlib.redirect_stdout(buf2):
    lg, lc, st = F.predict(FakeModel(), X, batch_size=4096)
assert buf2.getvalue() == "" and st["batch_cap"], "the batch size message should print only once"
cases += 1
FakeModel.seen.clear()
lg, lc, st = F.predict(FakeModel(), X[:1100], batch_size=1024)
assert (
    st["batch_cap"] is None and st["batch_size"] == 1024 and st["forward_calls"] == 2 and max(FakeModel.seen) == 1024
), st
cases += 1
lg, lc, st = F.predict(FakeModel(), X[:130], batch_size=64)
assert st["batch_cap"] is None and st["forward_calls"] == 3, st
cases += 1
try:
    F.check_batch_bound(torch.zeros((4096, 4, F.INPUT_LEN)))
    raise SystemExit("no raise at B=4096")
except ValueError as e:
    assert "too large for the custom kernels" in str(e)
    cases += 1
# 1984 = 2^31 // (512 * 2114).
F.check_batch_bound(torch.zeros((1024, 4, F.INPUT_LEN)))
F.check_batch_bound(torch.zeros((1984, 4, F.INPUT_LEN)))
cases += 1
try:
    F.check_batch_bound(torch.zeros((1985, 4, F.INPUT_LEN)))
    raise SystemExit("no raise at 1985")
except ValueError:
    cases += 1
assert (
    F._FIRST_FORWARD.get("wall_s") is not None
    and F._FIRST_FORWARD.get("n") is not None
    and F._FIRST_FORWARD["wall_s"] >= 0.0
), F._FIRST_FORWARD
cases += 1
try:
    F.check_batch_bound(torch.zeros((2048, 4, F.INPUT_LEN)))
    raise AssertionError("a batch of 2048 was accepted")
except ValueError as e:
    assert "too large for the custom kernels" in str(e)
lg, lc, st = F.predict(FakeModel(), X[:130], batch_size=64)
assert st["forward_calls"] == 3 and lg.shape == (130, F.OUTPUT_LEN)
assert "batch size at most" in open(F.__file__).read()
cases += 1
print(f"PASS test_batch_bound_cpu: {cases} cases")
