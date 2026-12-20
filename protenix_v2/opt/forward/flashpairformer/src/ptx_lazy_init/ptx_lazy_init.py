"""Skip random weight initialization while constructing the Protenix model.

This assumes a strict checkpoint load, which overwrites every parameter and persistent buffer. Set
PTX_LAZY_INIT to 1 to enable.
"""

import os, sys, time, json, hashlib, contextlib
import torch, torch.nn as nn

_PATCHED = []


def _noop_ret(t, *a, **k):
    return t


def _noop_none(*a, **k):
    return None


def _collect_targets():
    """Return (module, name, no-op) for each random init function to patch."""
    T = []
    for name in (
        "trunc_normal_", "normal_", "xavier_uniform_", "xavier_normal_", "kaiming_uniform_", "kaiming_normal_",
        "uniform_", "zeros_", "ones_", "constant_",
    ):
        # Don't patch these, as they may initialize non-persistent buffers.
        if name in ("zeros_", "ones_", "constant_"):
            continue
        if hasattr(nn.init, name):
            T.append((nn.init, name, _noop_ret))
    cand_attrs = (
        "trunc_normal_init_", "lecun_normal_init_", "he_normal_init_", "glorot_uniform_init_", "final_init_",
        "gating_init_", "normal_init_", "bias_init_zero_", "bias_init_one_", "ipa_point_weights_init_",
    )
    for modname, mod in list(sys.modules.items()):
        if mod is None or not (modname.startswith("protenix") or modname.startswith("openfold")):
            continue
        for a in cand_attrs:
            # Constant initializers are cheap, so leave them unpatched.
            if a in ("final_init_", "gating_init_", "bias_init_zero_", "bias_init_one_"):
                continue
            if hasattr(mod, a) and callable(getattr(mod, a)):
                T.append((mod, a, _noop_none))
    return T


@contextlib.contextmanager
def skip_random_init():
    targets = _collect_targets()
    saved = []
    for mod, a, rep in targets:
        saved.append((mod, a, getattr(mod, a)))
        setattr(mod, a, rep)
    try:
        yield [f"{m.__name__}.{a}" for m, a, _ in targets]
    finally:
        for mod, a, orig in saved:
            setattr(mod, a, orig)


def _sd_hashes(model):
    out = {}
    sd = model.state_dict(keep_vars=False)
    for k, v in sd.items():
        t = v.detach().to("cpu").contiguous()
        out[k] = (
            hashlib.sha256(
                t.view(torch.uint8).numpy().tobytes() if t.dtype != torch.bool else t.numpy().tobytes()
            ).hexdigest()
            + f"|{tuple(t.shape)}|{t.dtype}"
        )
    nb = {k for k, _ in model.named_buffers()} - set(sd.keys())
    for k, v in model.named_buffers():
        if k in nb:
            t = v.detach().to("cpu").contiguous()
            out["<nonpersistent>" + k] = (
                hashlib.sha256(
                    t.view(torch.uint8).numpy().tobytes() if t.dtype != torch.bool else t.numpy().tobytes()
                ).hexdigest()
                + f"|{tuple(t.shape)}|{t.dtype}"
            )
    return out


def install():
    """Patch InferenceRunner.init_model per PTX_LAZY_INIT and return the mode."""
    mode = os.environ.get("PTX_LAZY_INIT", "0")
    if mode not in ("1", "recheck"):
        return "off"
    import runner.inference as RI

    # Import model modules so their init helpers are patchable.
    import protenix.model.protenix  # noqa
    import protenix.model.modules.primitives  # noqa
    import protenix.model.triangular.layers  # noqa

    orig = RI.InferenceRunner.init_model
    report = {"mode": mode}

    def init_model(self):
        # Weights that the checkpoint lacks need their initial values.
        if not getattr(getattr(self, "configs", None), "load_strict", True):
            return orig(self)
        if mode == "recheck":
            t = time.time()
            orig(self)
            report["stock_construct_s"] = round(time.time() - t, 2)
            t = time.time()
            self.load_checkpoint() if hasattr(self, "load_checkpoint") else None
            report["stock_ckpt_s"] = round(time.time() - t, 2)
            report["stock_hashes"] = _sd_hashes(self.model); del self.model; torch.cuda.empty_cache()
        t = time.time()
        with skip_random_init() as patched:
            orig(self)
        report["lazy_construct_s"] = round(time.time() - t, 2)
        report["patched_fns"] = patched
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            self.print(
                f"[ptx_lazy_init] Built the model in {report['lazy_construct_s']:.1f}s without random initialization "
                f"(skipped {len(patched)} init functions). The checkpoint will be loaded next with strict=True."
            )

    RI.InferenceRunner.init_model = init_model
    if mode == "recheck":
        orig_load = RI.InferenceRunner.load_checkpoint

        def load_checkpoint(self):
            orig_load(self)
            if "stock_hashes" in report and "lazy_hashes" not in report and "lazy_construct_s" in report:
                report["lazy_hashes"] = _sd_hashes(self.model)
                sh, lh = report["stock_hashes"], report["lazy_hashes"]
                keys = sorted(set(sh) | set(lh))
                neq = [k for k in keys if sh.get(k) != lh.get(k)]
                report["n_tensors"] = len(keys)
                report["n_equal"] = len(keys) - len(neq)
                report["unequal"] = neq[:50]
                report["verdict"] = "IDENTICAL" if not neq else "DIFFERENT"
                self.print(
                    "[ptx_lazy_init] RECHECK state after loading the checkpoint: "
                    f"{report['n_equal']}/{report['n_tensors']} tensors have identical SHA-256 checksums (parameters, "
                    f"buffers and non-persistent buffers). Result: {report['verdict']}"
                )
                p = os.environ.get("PTX_LAZY_INIT_REPORT")
                if p:
                    slim = {k: v for k, v in report.items() if k not in ("stock_hashes", "lazy_hashes")}
                    slim["unequal_detail"] = {k: (sh.get(k), lh.get(k)) for k in neq[:50]}
                    json.dump(slim, open(p, "w"), indent=1)

        RI.InferenceRunner.load_checkpoint = load_checkpoint
    return mode
