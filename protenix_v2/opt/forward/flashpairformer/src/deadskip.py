"""Skip Protenix v2 sub-modules whose weights are all near zero.

Modules are listed in a manifest keyed to the checkpoint's SHA-256, and each is skipped only if a
probe shows its output is exactly zero. A skipped module's forward returns zeros. A listed module
can still be left unskipped, and `install.last_report` records why.
"""

from __future__ import annotations
import os
import hashlib, time
import torch

THR = 1e-30
KINDS = (
    "attention_pair_bias", "single_transition", "pair_transition", "tri_mul_out", "tri_mul_in", "tri_att_start",
    "tri_att_end", "outer_product_mean_msa", "msa_pair_weighted_averaging", "msa_transition", "transition_m",
)


def sha256_file(path, block=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def near_dead_instances(model, thr=THR):
    """Return {name: (module, kind, max |weight|)} for KINDS modules with all weights below `thr`."""
    out = {}
    for name, mod in model.named_modules():
        kind = name.split(".")[-1]
        if kind not in KINDS:
            continue
        ps = [p for p in mod.parameters(recurse=True)]
        if not ps:
            continue
        mx = max(float(p.detach().float().abs().max()) for p in ps)
        if mx < thr:
            out[name] = (mod, kind, mx)
    return out


def _width(*cands):
    """Return the first channel width found among LayerNorm modules or ints."""
    for c in cands:
        if c is None:
            continue
        if isinstance(c, int):
            return c
        ns = getattr(c, "normalized_shape", None)
        if ns is not None:
            return int(ns[0] if isinstance(ns, (tuple, list, torch.Size)) else ns)
        w = getattr(c, "weight", None)
        if w is not None:
            return int(w.shape[-1])
    raise AttributeError("width")


def _probe_inputs(kind, mod, N, device, dtype, gen):
    """Return (args, kwargs, base) of random inputs, where base is the residual input or None."""

    def rnd(*shape, scale):
        return (torch.randn(*shape, generator=gen, device=device, dtype=torch.float32) * scale).to(dtype)

    if kind == "attention_pair_bias":
        c_a = _width(getattr(mod, "layernorm_a", None), getattr(getattr(mod, "attention", None), "c_q", None))
        c_z = _width(
            getattr(mod, "layernorm_z", None), getattr(getattr(mod, "linear_nobias_z", None), "in_features", None)
        )
        s = rnd(N, c_a, scale=30.0)
        z = rnd(N, N, c_z, scale=40.0)
        return (), dict(a=s, s=None, z=z), s
    if kind in ("single_transition", "pair_transition", "msa_transition", "transition_m"):
        c = _width(getattr(mod, "layernorm1", None), getattr(mod, "c_in", None))
        x = rnd(N, c, scale=30.0) if kind == "single_transition" else rnd(N, N, c, scale=40.0)
        return (x,), {}, x
    if kind in ("tri_mul_out", "tri_mul_in"):
        c = _width(getattr(mod, "layer_norm_in", None), getattr(mod, "layernorm_in", None), getattr(mod, "c_z", None))
        z = rnd(N, N, c, scale=40.0)
        mask = torch.ones(N, N, device=device, dtype=dtype)
        return (z.clone(),), dict(mask=mask, inplace_safe=False, _add_with_inplace=False), z
    if kind in ("tri_att_start", "tri_att_end"):
        c = _width(getattr(mod, "layer_norm", None), getattr(mod, "c_in", None))
        z = rnd(N, N, c, scale=40.0)
        mask = torch.ones(N, N, device=device, dtype=dtype)
        return (z,), dict(mask=mask, inplace_safe=False, chunk_size=None), z
    if kind == "outer_product_mean_msa":
        m = rnd(
            8,
            N,
            _width(getattr(mod, "layer_norm", None), getattr(mod, "layernorm_m", None), getattr(mod, "c_m", None)),
            scale=10.0,
        )
        return (m,), dict(mask=None, chunk_size=None, inplace_safe=False), None
    if kind == "msa_pair_weighted_averaging":
        m = rnd(8, N, _width(getattr(mod, "layernorm_m", None), getattr(mod, "c_m", None)), scale=10.0)
        z = rnd(N, N, _width(getattr(mod, "layernorm_z", None), getattr(mod, "c_z", None)), scale=40.0)
        return (m, z), {}, m
    raise KeyError(kind)


def probe(mod, kind, sizes=(64, 160), device="cuda", dtype=torch.bfloat16, seed=0, autocast=True):
    """Check that the module outputs exact zeros and leaves its residual bitwise unchanged."""
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    rows = []
    ok = True
    n_exc = 0
    n_mismatch = 0
    for N in sizes:
        try:
            args, kw, base = _probe_inputs(kind, mod, N, device, dtype, gen)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
                try:
                    out = mod(*args, **kw)
                except TypeError:
                    kw2 = {k: v for k, v in kw.items() if k not in ("_add_with_inplace", "inplace_safe", "chunk_size")}
                    out = mod(*args, **kw2)
            if isinstance(out, (tuple, list)):
                out = out[0]
            absmax = float(out.float().abs().max())
            allzero = bool((out == 0).all())
            negzero = bool(torch.signbit(out).any())
            ident = None
            if base is not None and base.shape == out.shape:
                bsum = base + out.to(base.dtype)
                ident = bool(
                    torch.equal(
                        bsum.view(torch.int16) if bsum.dtype in (torch.bfloat16, torch.float16) else bsum,
                        base.view(torch.int16) if base.dtype in (torch.bfloat16, torch.float16) else base,
                    )
                )
            r = {
                "N": N,
                "out_shape": list(out.shape),
                "out_dtype": str(out.dtype),
                "absmax": absmax,
                "all_zero": allzero,
                "has_neg_zero": negzero,
                "base_plus_out_bitwise_base": ident,
            }
            good = allzero and (ident in (True, None))
            ok &= good
            n_mismatch += not good
            r["status"] = "PASS" if good else "MISMATCH"
        except Exception as e:  # Treat an exception as a failed probe.
            r = {"N": N, "status": "EXCEPTION", "error": (type(e).__name__ + ": " + str(e))[:300]}
            ok = False
            n_exc += 1
        rows.append(r)
    probe.last_status = "PASS" if ok else ("EXCEPTION" if n_exc and not n_mismatch else "MISMATCH")
    return ok, rows


def build_manifest(model, ckpt_path, sizes=(64, 160), device="cuda", thr=THR):
    t0 = time.time()
    inst = near_dead_instances(model, thr)
    man = {
        "format": "deadskip_manifest/v1",
        "created": time.strftime("%FT%TZ", time.gmtime()),
        "checkpoint_path": ckpt_path,
        "checkpoint_sha256": sha256_file(ckpt_path),
        "thr_absmax": thr,
        "probe_sizes": list(sizes),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch": torch.__version__,
        "modules": [],
    }
    for name, (mod, kind, mx) in sorted(inst.items()):
        ok, rows = probe(mod, kind, sizes=sizes, device=device)
        man["modules"].append(
            {
                "path": name,
                "class": type(mod).__name__,
                "kind": kind,
                "param_absmax": mx,
                "n_params": sum(p.numel() for p in mod.parameters()),
                "probe_pass": ok,
                "probe_status": getattr(probe, "last_status", None),
                "probe_rows": rows,
            }
        )
        print(
            f"[deadskip] {name:70s} {kind:22s} |w|max {mx:.2e} probe={'PASS' if ok else 'FAIL'} "
            + " ".join(f"N{r.get('N')}:absmax={r.get('absmax', 'ERR')}" for r in rows),
            flush=True,
        )
    man["n_near_dead"] = len(inst)
    man["n_probe_pass"] = sum(m["probe_pass"] for m in man["modules"])
    man["seconds"] = round(time.time() - t0, 1)
    return man


_ORIG = {}


def _zeros_forward(mod, kind):
    def fwd(*args, **kw):
        # Return zeros shaped like the residual input, in the autocast dtype when enabled.
        if kind == "attention_pair_bias":
            base = kw.get("a", args[0] if args else None)
        elif kind == "msa_pair_weighted_averaging":
            base = args[0] if args else kw.get("m")
        else:
            base = args[0] if args else next(iter(kw.values()))
        dt = torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled() else base.dtype
        return torch.zeros(base.shape, device=base.device, dtype=dt)

    return fwd


def install(model, manifest, ckpt_path=None, reprobe=True, sizes=None, device="cuda"):
    """Patch verified manifest modules to return zeros, and return their paths."""
    if ckpt_path is not None:
        sha = sha256_file(ckpt_path)
        if sha != manifest["checkpoint_sha256"]:  # A different checkpoint forces a re-probe rather than an error.
            reprobe = True
            print(
                f"[deadskip] Checkpoint sha256 {sha[:12]} does not match the manifest "
                f"({manifest['checkpoint_sha256'][:12]}). Rechecking the listed modules with the loaded "
                f"weights. A module is skipped only if its weights are below {manifest['thr_absmax']:g} and "
                "its output is exactly zero.",
                flush=True,
            )
    mods = dict(model.named_modules())
    skipped = []
    report = []

    def stay(m, reason, detail=""):
        report.append({"path": m["path"], "action": "STOCK", "reason": reason, "detail": detail})
        if reason.startswith("LIVE_PROBE") or os.environ.get("MODEL_OPT_VERBOSE") == "1":
            print(f"[deadskip] Not skipping {m['path']}: {reason}{(' — ' + detail) if detail else ''}", flush=True)

    for m in manifest["modules"]:
        if not m["probe_pass"]:
            stay(m, "MANIFEST_PROBE_" + str(m.get("probe_status") or "FAIL"))
            continue
        mod = mods.get(m["path"])
        if mod is None or type(mod).__name__ != m["class"]:
            stay(m, "CLASS_MISMATCH", f"expected {m['class']}, found {type(mod).__name__ if mod is not None else None}")
            continue
        mx = max(float(p.detach().float().abs().max()) for p in mod.parameters())
        if mx >= manifest["thr_absmax"]:
            stay(
                m,
                "WEIGHTS_CHANGED",
                f"max absolute weight {mx:.3g} >= threshold {manifest['thr_absmax']:g} (the checkpoint "
                "may not match the manifest)",
            )
            continue
        if reprobe:
            ok, rows = probe(mod, m["kind"], sizes=tuple(sizes or manifest["probe_sizes"]), device=device)
            if not ok:
                st = getattr(probe, "last_status", "FAIL")
                if st == "EXCEPTION":
                    stay(
                        m,
                        "LIVE_PROBE_EXCEPTION (failed to run the module to check its output: fix or guard the "
                        "patched forward method, then call install() again)",
                        "; ".join(r.get("error", "") for r in rows if r.get("status") == "EXCEPTION")[:300],
                    )
                else:
                    stay(
                        m,
                        "LIVE_PROBE_MISMATCH (module output is not zero in this environment)",
                        "; ".join(
                            f"N{r.get('N')}: absmax={r.get('absmax')} negzero={r.get('has_neg_zero')} "
                            f"ident={r.get('base_plus_out_bitwise_base')}"
                            for r in rows
                            if r.get("status") == "MISMATCH"
                        )[:300],
                    )
                continue
        _ORIG[m["path"]] = mod.forward
        mod.forward = _zeros_forward(mod, m["kind"])
        skipped.append(m["path"])
        report.append({"path": m["path"], "action": "SKIPPED"})
    n_pass = sum(1 for m in manifest["modules"] if m["probe_pass"])
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(
            f"[deadskip] installed: skipping {len(skipped)}/{n_pass} eligible modules (output is exactly zero), "
            f"{sum(1 for r in report if r['action'] == 'STOCK')} not skipped: "
            + ", ".join(f"{r['path']} [{r['reason'].split(' ')[0]}]" for r in report if r["action"] == "STOCK"),
            flush=True,
        )
    install.last_report = report
    return skipped


def remove(model):
    mods = dict(model.named_modules())
    for path, f in list(_ORIG.items()):
        if path in mods:
            mods[path].forward = f
        _ORIG.pop(path, None)
