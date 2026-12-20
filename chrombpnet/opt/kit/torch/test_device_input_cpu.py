#!/usr/bin/env python
"""CPU test: predict() on a device-resident tensor matches host-array input bitwise."""

import os, sys, io, contextlib, numpy as np, torch

os.environ["MODEL_OPT_VERBOSE"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
torch.Tensor.cuda = lambda self, *a, **k: self
torch.cuda.synchronize = lambda *a, **k: None
torch.cuda.get_device_name = lambda i=0: "cpu-test"
from chrombpnet_k1 import forward as F


class FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.linspace(0.5, 1.5, F.OUTPUT_LEN))
        self.tile = "fake"
        self.head = "serial"
        self.counts_mode = "exact"

    def forward(self, x):
        assert x.dtype == torch.float32 and x.shape[1] == 4 and x.is_contiguous(), (x.dtype, x.shape, x.is_contiguous())
        p = x[:, 0, : F.OUTPUT_LEN] * self.w + x[:, 1, : F.OUTPUT_LEN] * 0.25 - x[:, 2, : F.OUTPUT_LEN]
        c = x.sum(dim=(1, 2)).reshape(-1, 1) * 0.001
        return p, c


rng = np.random.default_rng(0)
N = 130
X = np.zeros((N, F.INPUT_LEN, 4), dtype=np.int8)
X[np.arange(N)[:, None], np.arange(F.INPUT_LEN)[None, :], rng.integers(0, 4, (N, F.INPUT_LEN))] = 1
m = FakeModel()
cases = 0
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    lg_h, lc_h, st_h = F.predict(m, X, batch_size=64)
with contextlib.redirect_stdout(buf):
    lg_d, lc_d, st_d = F.predict(m, torch.from_numpy(X), batch_size=64)
assert (
    st_h["input"]["kind"] == "host array"
    and st_d["input"]["kind"].startswith("device-resident tensor")
    and st_d["input"]["layout"] == "NL4"
), (st_h["input"], st_d["input"])
assert (
    lg_d.shape == (N, F.OUTPUT_LEN)
    and (lg_d.view(np.uint32) == lg_h.view(np.uint32)).all()
    and (lc_d.view(np.uint32) == lc_h.view(np.uint32)).all()
)
cases += 1
Xm = torch.from_numpy(X).permute(0, 2, 1).float().contiguous()
with contextlib.redirect_stdout(buf):
    lg_m, lc_m, st_m = F.predict(m, Xm, batch_size=64)
assert (
    st_m["input"]["layout"] == "N4L"
    and (lg_m.view(np.uint32) == lg_h.view(np.uint32)).all()
    and (lc_m.view(np.uint32) == lc_h.view(np.uint32)).all()
)
cases += 1
assert st_d["padded_rows"] == st_h["padded_rows"] == 64 * 3 - N and st_d["forward_calls"] == 3
cases += 1
try:
    F.predict(m, torch.zeros((N, 7, 9), dtype=torch.int8))
    raise SystemExit("a bad shape was accepted")
except ValueError as e:
    assert "input tensor must be one-hot with shape" in str(e)
    cases += 1
out = buf.getvalue()
assert out.count("Reading the input in place") == 1 and "layout NL4" in out, out
cases += 1
with contextlib.redirect_stdout(buf):
    lg_t, lc_t, st_t = F.predict(
        FakeModelNoParams := type(
            "NP", (), {"tile": "f", "head": "s", "counts_mode": "e", "__call__": lambda self, x: m(x)}
        )(),
        torch.from_numpy(X),
        batch_size=64,
    )
assert st_t["input"]["kind"] == "host tensor" and (lg_t.view(np.uint32) == lg_h.view(np.uint32)).all()
cases += 1
print(f"PASS test_device_input_cpu: {cases} cases")
