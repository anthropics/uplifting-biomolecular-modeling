"""Check the row-sharded RF3 confidence head on CPU against upstream's dense head."""

from __future__ import annotations

import glob
import hashlib
import io
import json
import os
import sys
import tarfile
import tempfile
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
OPT = os.path.dirname(os.path.dirname(HERE))
KIT = os.path.dirname(OPT)
if OPT not in sys.path:
    sys.path.insert(0, OPT)

try:
    import torch  # noqa: F401

    HAVE_TORCH = True
except Exception:  # noqa: BLE001
    HAVE_TORCH = False


def _have_core() -> bool:
    try:
        from rosettafold3_opt import _core

        D = _core.load("mem.rowpair.dist")
        return hasattr(D, "gather_rows_to_rank0_host")
    except Exception:  # noqa: BLE001
        return False


C_Z, C_S, C_SIN, NLAYERS = 32, 16, 449, 2
CFG = {
    "plddt": {"max_value": 1.0, "n_bins": 50},
    "pae": {"max_value": 32, "n_bins": 64},
    "pde": {"max_value": 32, "n_bins": 64},
    "exp_resolved": {"max_value": 1, "n_bins": 2},
}
HEAD_KW = dict(
    n_pairformer_layers=NLAYERS,
    pairformer={},
    n_bins_pae=64,
    n_bins_pde=64,
    n_bins_plddt=50,
    n_bins_exp_resolved=2,
    use_Cb_distances=False,
    use_af3_style_binning_and_final_layer_norms=True,
    symmetrize_Cb_logits=True,
)
STOCK_FILES = {
    "models/rf3/src/rf3/model/layers/af3_auxiliary_heads.py": "rf3.model.layers.af3_auxiliary_heads",
    "models/rf3/src/rf3/metrics/metric_utils.py": "rf3.metrics.metric_utils",
    "models/rf3/src/rf3/metrics/predicted_error.py": "rf3.metrics.predicted_error",
    "models/rf3/src/rf3/utils/predicted_error.py": "rf3.utils.predicted_error",
}
STANDIN_RF3_STRUCTURE = '''
import torch
import torch.nn as nn


def linearNoBias(dim_in, dim_out):
    return nn.Linear(dim_in, dim_out, bias=False)


class PairformerBlock(nn.Module):
    """Simplified block for testing the confidence head on the CPU."""

    def __init__(self, c_s, c_z, **kw):
        super().__init__()
        self.ln = nn.LayerNorm(c_z)
        self.lin = nn.Linear(c_z, c_z)
        self.s_lin = nn.Linear(c_z, c_s)

    def z_update(self, Z):
        return self.lin(torch.relu(self.ln(Z)))

    def forward(self, S_I, Z_II):
        Z_II = Z_II + self.z_update(Z_II)
        if S_I is not None:
            S_I = S_I + self.s_lin(Z_II.mean(dim=-2))                          # S takes the pair operand's batch rank, as the real block's broadcasting does
        return S_I, Z_II
'''
STUB_MODULES = {
    "foundry.metrics.metric": "class Metric:\n    pass\n",
    "rf3.chemical": "NHEAVY = 23\n",
}


def _stock_archive() -> str:
    hits = sorted(glob.glob(os.path.join(KIT, "stock", "foundry-*.tar.gz")))
    if not hits:
        raise FileNotFoundError(f"no stock/foundry-*.tar.gz under {KIT}")
    return hits[0]


def _optional_stub(name: str):
    try:
        __import__(name)
        return
    except Exception:  # noqa: BLE001
        pass
    import typing

    mod = types.ModuleType(name)
    if name == "jaxtyping":

        class _Ann:
            def __class_getitem__(cls, item):
                return typing.Any

        mod.Float = mod.Bool = mod.Int = _Ann
    elif name == "beartype.typing":
        mod.Any = typing.Any
        parent = types.ModuleType("beartype")
        parent.typing = mod
        sys.modules.setdefault("beartype", parent)
    elif name == "biotite.structure":
        mod.AtomArray = type("AtomArray", (), {})
        mod.AtomArrayStack = type("AtomArrayStack", (), {})
        parent = types.ModuleType("biotite")
        parent.structure = mod
        sys.modules.setdefault("biotite", parent)
    elif name == "omegaconf":
        mod.DictConfig = dict
    elif name in ("einops", "tree", "pandas"):
        pass
    sys.modules[name] = mod


_PRIVATE = tempfile.TemporaryDirectory()


def load_rf3():
    """Build a temporary rf3 package from upstream files and stubs.

    Returns (AH, MU, ME, PE): the auxiliary heads, metric_utils, metrics.predicted_error and
    utils.predicted_error modules.
    """
    for name in ("jaxtyping", "beartype.typing", "biotite.structure", "omegaconf", "einops", "tree", "pandas"):
        _optional_stub(name)
    tgz = _stock_archive()
    h = hashlib.sha256(open(tgz, "rb").read())
    for modname in sorted({"rf3.model.RF3_structure": STANDIN_RF3_STRUCTURE, **STUB_MODULES}):
        h.update(
            modname.encode()
            + b"\0"
            + {"rf3.model.RF3_structure": STANDIN_RF3_STRUCTURE, **STUB_MODULES}[modname].encode()
            + b"\0"
        )
    root = os.path.join(_PRIVATE.name, f"rf3_tpconf_ref_{h.hexdigest()[:12]}")
    done = os.path.join(root, ".complete")
    if not os.path.exists(done):
        tmp = root + f".{os.getpid()}"
        with tarfile.open(tgz, "r:gz") as tf:
            members = {m.name: m for m in tf.getmembers()}
            for suffix, modname in STOCK_FILES.items():
                hit = [n for n in members if n.endswith(suffix)]
                assert len(hit) == 1, (suffix, hit)
                dst = os.path.join(tmp, *modname.split(".")) + ".py"
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                with open(dst, "wb") as f:
                    f.write(tf.extractfile(members[hit[0]]).read())
        extra = {"rf3.model.RF3_structure": STANDIN_RF3_STRUCTURE, **STUB_MODULES}
        for modname, src in extra.items():
            dst = os.path.join(tmp, *modname.split(".")) + ".py"
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(dst, "w") as f:
                f.write(src)
        for d, _sub, _files in os.walk(tmp):
            if d != tmp and not os.path.exists(os.path.join(d, "__init__.py")):
                open(os.path.join(d, "__init__.py"), "w").close()
        open(os.path.join(tmp, ".complete"), "w").close()
        try:
            os.rename(tmp, root)
        except OSError:
            import shutil

            shutil.rmtree(tmp, ignore_errors=True)
    for m in [m for m in sys.modules if m in ("rf3", "foundry") or m.startswith(("rf3.", "foundry."))]:
        if getattr(sys.modules[m], "__file__", "") and not str(getattr(sys.modules[m], "__file__", "")).startswith(
            root
        ):
            sys.modules.pop(m, None)
    if root not in sys.path:
        sys.path.insert(0, root)
    import importlib

    importlib.invalidate_caches()
    AH = importlib.import_module("rf3.model.layers.af3_auxiliary_heads")
    MU = importlib.import_module("rf3.metrics.metric_utils")
    ME = importlib.import_module("rf3.metrics.predicted_error")
    PE = importlib.import_module("rf3.utils.predicted_error")
    return AH, MU, ME, PE


def synthetic(I: int, chains, ligand_chain, seed: int = 0, batched: bool = False, **head_kw):
    """Build seeded inputs and a seeded ConfidenceHead, identical on every rank."""
    import numpy as np
    import torch

    AH, MU, ME, PE = load_rf3()
    g = torch.Generator().manual_seed(seed)
    head = AH.ConfidenceHead(c_s=C_S, c_z=C_Z, **{**HEAD_KW, **head_kw})
    with torch.no_grad():
        for p_ in head.parameters():
            p_.copy_(torch.randn(p_.shape, generator=g) * (0.3 / max(1.0, float(p_.shape[-1])) ** 0.5))
        for ln in (head.layernorm_pae, head.layernorm_pde, head.layernorm_plddt, head.layernorm_exp_resolved):
            ln.weight.copy_(1.0 + 0.1 * torch.randn(ln.weight.shape, generator=g))
            ln.bias.copy_(0.1 * torch.randn(ln.bias.shape, generator=g))
    head.eval()
    sizes = list(chains)
    assert sum(sizes) == I
    asym = torch.cat([torch.full((n,), k, dtype=torch.long) for k, n in enumerate(sizes)])
    is_ligand = (asym == ligand_chain) if ligand_chain is not None else torch.zeros(I, dtype=torch.bool)
    names = [chr(ord("A") + k) for k in range(len(sizes))]
    chain_iid = np.array([names[int(a)] for a in asym])
    n_atoms = 2 * I
    X = torch.cumsum(torch.randn(1, n_atoms, 3, generator=g) * 2.2, dim=1)
    rep_atoms = torch.arange(I) * 2
    seq = torch.randint(0, 20, (I,), generator=g)
    is_real_atom = torch.rand(I, 23, generator=g) < 0.5
    is_real_atom[:, 0] = True
    atom_array = types.SimpleNamespace(
        chain_id=np.array([names[int(asym[t])] for t in range(I) for _ in range(int(is_real_atom[t].sum()))])
    )
    d = {
        "head": head,
        "S_inputs": torch.randn(1, I, C_SIN, generator=g),
        "S_trunk": torch.randn(1, I, C_S, generator=g),
        "Z": torch.randn(1, I, I, C_Z, generator=g) * 1.5 + 0.2,
        "X": X,
        "rep_atoms": rep_atoms,
        "seq": seq,
        "asym": asym,
        "is_ligand": is_ligand,
        "batched": bool(batched),
        "chain_iid": chain_iid,
        "is_real_atom": is_real_atom,
        "atom_array": atom_array,
        "cfg": types.SimpleNamespace(**{k: types.SimpleNamespace(**v) for k, v in CFG.items()}),
    }
    if not batched:
        for k in ("S_inputs", "S_trunk", "Z"):
            d[k] = d[k][0]
    return d, (AH, MU, ME, PE)


def dense_reference(d, mods):
    """Run upstream RF3 code on the dense tensors as the reference."""
    import torch

    AH, MU, ME, PE = mods
    with torch.no_grad():
        out = d["head"](d["S_inputs"], d["S_trunk"], d["Z"], d["X"], d["seq"], d["rep_atoms"])
        pae_logits, pde_logits = out["pae_logits"], out["pde_logits"]
        tm = {"ptm": ME.compute_ptm(pae_logits, None)}
        iptm = ME.ComputeIPTM.compute(
            object.__new__(ME.ComputeIPTM), pae=pae_logits, asym_id=d["asym"], is_ligand=d["is_ligand"]
        )
        tm["iptm"] = torch.as_tensor(iptm["iptm_0"]).reshape(1)
        for k in ("iptm_protein_protein", "iptm_protein_ligand", "iptm_ligand_ligand"):
            tm[k] = torch.as_tensor(iptm[f"{k}_0"]).reshape(1)
        ptm_metric = ME.ComputePTM.compute(object.__new__(ME.ComputePTM), pae=pae_logits, asym_id=d["asym"])
        comp = PE.compile_af3_style_confidence_outputs(
            out["plddt_logits"],
            pae_logits,
            pde_logits,
            d["chain_iid"],
            d["is_real_atom"],
            d["atom_array"],
            d["cfg"],
            batch_idx=0,
        )
    return {"out": out, "tm": tm, "metrics": {"ptm": ptm_metric, "iptm": iptm}, "compile": comp}


def _numel_guard():
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_flatten

    class Guard(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.max_numel, self.where = 0, None

        def __torch_dispatch__(self, func, types_, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            for t in tree_flatten(out)[0]:
                if isinstance(t, torch.Tensor) and t.numel() > self.max_numel:
                    self.max_numel, self.where = int(t.numel()), str(func)
            return out

    return Guard()


def entry_tpconf(I: int, chains, ligand_chain, rows, batched=False):
    import torch
    from rosettafold3_opt import _core, tp_conf

    D = _core.load("mem.rowpair.dist")
    T = _core.load("mem.rowpair.transition")
    C = _core.load("mem.rowpair.confidence")
    SH = _core.load("mem.rowpair.shard")
    P, r = D.world()
    lay = D.Layout.checked(I, P, r, 1)
    d, mods = synthetic(I, chains, ligand_chain, batched=batched)
    AH, MU, ME, PE = mods
    head = d["head"]
    z_loc = SH.shard_rows(d["Z"], lay, dim=-3).clone()

    def make_pair_stack_fn(probe: bool):
        def pair_stack_fn(z, S):
            if not probe and S.dim() == 2:  # Upstream broadcasts S against [1, I, I, c] when coordinates are given.
                S = S.unsqueeze(0)
            for blk in head.pairformer:
                T.transition_rows(blk.z_update, z, lay, rows, add=True)
                S = S + blk.s_lin(C.gather_single_rows(z.mean(dim=-2), lay))
            return z, S

        return pair_stack_fn

    pair_stack_fn = make_pair_stack_fn(False)

    rf3 = tp_conf.RF3Fns(MU.find_bin_midpoints, MU.unbin_logits, AH.discretize_distance_matrix)
    res = {"P": P, "I": I, "R": lay.R, "bounds": lay.bounds, "rows": rows, "checks": {}, "metrics": {}}
    guard = _numel_guard()
    t0 = time.monotonic()
    H = _core.load("mem.rowpair.heads")
    plan = H.ZTrunkPlan(z_loc, passes=1, free=False, park=False, name="z_trunk")
    with guard:
        out = tp_conf.run_confidence_sharded(
            head,
            z_trunk_shard=z_loc,
            layout=lay,
            S_inputs_I=d["S_inputs"],
            S_trunk_I=d["S_trunk"],
            X_pred_L=d["X"],
            rep_atoms=d["rep_atoms"],
            pair_stack_fn=pair_stack_fn,
            asym_id=d["asym"],
            is_ligand=d["is_ligand"],
            rf3=rf3,
            pae=(CFG["pae"]["max_value"], CFG["pae"]["n_bins"]),
            pde=(CFG["pde"]["max_value"], CFG["pde"]["n_bins"]),
            rows=rows,
            plan=plan,
        )
    plan.end(0, device_needed_next=False)
    plan.close()
    out.pop("moments", None)
    res["metrics"]["sharded_s"] = round(time.monotonic() - t0, 3)
    lim = I * I * 64
    mx = torch.tensor([float(guard.max_numel)], dtype=torch.float64)
    D.allreduce_(mx, "max")
    res["metrics"]["max_numel_any_rank"] = int(mx.item())
    res["metrics"]["max_numel_where_rank_local"] = guard.where
    res["metrics"]["numel_limit_IxIx64"] = lim
    res["checks"]["numel_below_IxIx64_every_rank"] = bool(mx.item() < lim)
    bad = 0
    if r > 0:
        bad += int(out["pae"] is not None) + int(out["pde"] is not None) + int(out["tm"] is not None)
    bad += int(out["plddt_logits"] is None) + int(out["exp_resolved_logits"] is None)
    badt = torch.tensor([float(bad)], dtype=torch.float64)
    D.allreduce_(badt, "sum")
    res["checks"]["rank_contract"] = bool(badt.item() == 0)
    EV = _core.load("mem.rowpair.evidence")
    res["census"] = {k: v for k, v in EV.schedule().items() if str(k).startswith(("conf", "host_gather"))}
    res["checks"]["census_words"] = bool(
        res["census"].get("conf") == "rows"
        and res["census"].get("conf_finish") == "rowstats"
        and res["census"].get("conf_ln") == "global"
        and int(res["census"].get("conf_gathers", -1)) == 0
        and res["census"].get("conf_collect") == "host"
        and res["census"].get("conf_probe") == "none"
        and "host_gather_cols" in res["census"]
    )
    pplan = H.ZTrunkPlan(z_loc, passes=1, free=False, park=False, name="z_trunk.probe")
    with guard:
        pout = tp_conf.run_confidence_sharded(
            head,
            z_trunk_shard=z_loc,
            layout=lay,
            S_inputs_I=d["S_inputs"],
            S_trunk_I=d["S_trunk"],
            X_pred_L=None,
            rep_atoms=d["rep_atoms"],
            pair_stack_fn=make_pair_stack_fn(True),
            asym_id=d["asym"],
            is_ligand=d["is_ligand"],
            rf3=rf3,
            rows=rows,
            plan=pplan,
            last_use=False,
        )
    pplan.end(0, device_needed_next=True)
    pplan.close()
    pout.pop("moments", None)
    pbad = (
        int(pout["pae"] is not None)
        + int(pout["pde"] is not None)
        + int(pout["tm"] is not None)
        + int(pout["plddt_logits"] is None)
    )
    pbadt = torch.tensor([float(pbad)], dtype=torch.float64)
    D.allreduce_(pbadt, "sum")
    res["checks"]["probe_rank_contract"] = bool(pbadt.item() == 0)
    res["checks"]["probe_census"] = bool(EV.schedule().get("conf_probe") == "plddt_only")
    mx2 = torch.tensor([float(guard.max_numel)], dtype=torch.float64)
    D.allreduce_(mx2, "max")
    res["checks"]["numel_below_IxIx64_every_rank"] = bool(
        res["checks"]["numel_below_IxIx64_every_rank"] and mx2.item() < lim
    )
    if r != 0:
        return None
    ref = dense_reference(d, mods)
    # Sharded LayerNorm statistics are summed in a different order, so results are not bit-identical.
    tol_tm, tol_E, tol_summary, tol_s = 1e-6, 1e-4, 1e-3, 1e-5

    def cmp(name, a, b, tol):
        a = a.detach().double().cpu().reshape(-1)
        b = b.detach().double().cpu().reshape(-1)
        diff = float((a - b).abs().max()) if a.numel() else 0.0
        res["metrics"][name + "_maxdiff"] = diff
        res["metrics"][name + "_bitwise"] = bool(torch.equal(a, b))
        res["checks"][name] = bool(a.shape == b.shape and diff <= tol)

    for k in tp_conf.TM_KEYS:
        cmp("tm_" + k, out["tm"][k], ref["tm"][k], tol_tm)
    cmp("E_pae", out["pae"], ref["compile"]["pae"], tol_E)
    cmp("E_pde", out["pde"], ref["compile"]["pde"], tol_E)
    cmp("plddt_logits", out["plddt_logits"], ref["out"]["plddt_logits"], tol_s)
    cmp("exp_resolved_logits", out["exp_resolved_logits"], ref["out"]["exp_resolved_logits"], tol_s)
    with torch.no_grad():
        pref = d["head"](d["S_inputs"], d["S_trunk"], d["Z"], None, d["seq"], d["rep_atoms"])
    cmp("probe_plddt_logits", pout["plddt_logits"], pref["plddt_logits"], tol_s)
    cmp("probe_exp_resolved_logits", pout["exp_resolved_logits"], pref["exp_resolved_logits"], tol_s)
    res["checks"]["E_on_host"] = bool(out["pae"].device.type == "cpu" and out["pde"].device.type == "cpu")
    res["checks"]["E_shape"] = bool(tuple(out["pae"].shape) == (1, I, I) and tuple(out["pde"].shape) == (1, I, I))
    comp = tp_conf.compile_on_expected(
        PE, out["plddt_logits"], out["pae"], out["pde"], d["chain_iid"], d["is_real_atom"], d["atom_array"],
        d["cfg"],
        batch_idx=0,
    )
    res["checks"]["unbin_restored"] = bool(PE.unbin_logits is MU.unbin_logits)
    sc, sr = comp["summary_confidences"], ref["compile"]["summary_confidences"]
    res["checks"]["summary_keys"] = bool(sorted(sc) == sorted(sr))
    worst = 0.0

    def _flat(x):
        if isinstance(x, (list, tuple)):
            for y in x:
                yield from _flat(y)
        elif isinstance(x, bool) or x is None:
            yield x
        else:
            yield float(x)

    exact = True
    for k in sr:
        fa, fb = list(_flat(sc.get(k))), list(_flat(sr[k]))
        if len(fa) != len(fb):
            worst = float("inf")
            exact = False
            continue
        for x, y in zip(fa, fb):
            if isinstance(x, float) and isinstance(y, float):
                worst = max(worst, abs(x - y))
                exact = exact and x == y
            else:
                exact = exact and x == y
                if x != y:
                    worst = float("inf")
    res["metrics"]["summary_maxdiff"] = worst
    res["metrics"]["summary_identical"] = exact
    res["checks"]["summary_confidences"] = bool(worst <= tol_summary)
    pm, pr = comp["confidences"]["pae"], ref["compile"]["confidences"]["pae"]
    res["checks"]["confidences_pae_matrix"] = bool(
        len(pm) == len(pr) == I and max(abs(x - y) for ra, rb in zip(pm, pr) for x, y in zip(ra, rb)) <= 0.011
    )
    res["checks"]["confidences_keys"] = bool(sorted(comp["confidences"]) == sorted(ref["compile"]["confidences"]))
    mt = tp_conf.metrics_from_tm([out["tm"]])
    res["checks"]["metrics_keys"] = bool(
        sorted(mt["ptm"]) == sorted(ref["metrics"]["ptm"]) and sorted(mt["iptm"]) == sorted(ref["metrics"]["iptm"])
    )
    res["metrics"]["tm_sharded"] = {k: float(out["tm"][k][0]) for k in tp_conf.TM_KEYS}
    res["metrics"]["tm_dense"] = {k: float(ref["tm"][k][0]) for k in tp_conf.TM_KEYS}
    res["ok"] = all(res["checks"].values())
    return res


def entry_ztrunk(I: int, chains, ligand_chain, rows, batched=False):
    """Check that resident, in-place and host-offloaded trunk shards give bit-identical head outputs."""
    import torch
    from rosettafold3_opt import _core, tp_conf

    D = _core.load("mem.rowpair.dist")
    T = _core.load("mem.rowpair.transition")
    C = _core.load("mem.rowpair.confidence")
    SH = _core.load("mem.rowpair.shard")
    H = _core.load("mem.rowpair.heads")
    TP = _core.load("mem.rowpair.template")
    EV = _core.load("mem.rowpair.evidence")
    P, r = D.world()
    lay = D.Layout.checked(I, P, r, 1)
    d, mods = synthetic(I, chains, ligand_chain, batched=batched)
    AH, MU, ME, PE = mods
    head = d["head"]
    z_ref = SH.shard_rows(d["Z"], lay, dim=-3).clone()
    nbytes = int(z_ref.untyped_storage().nbytes())
    rf3 = tp_conf.RF3Fns(MU.find_bin_midpoints, MU.unbin_logits, AH.discretize_distance_matrix)

    def make_pair_stack_fn(probe: bool):
        def pair_stack_fn(z, S):
            if not probe and S.dim() == 2:
                S = S.unsqueeze(0)
            for blk in head.pairformer:
                T.transition_rows(blk.z_update, z, lay, rows, add=True)
                S = S + blk.s_lin(C.gather_single_rows(z.mean(dim=-2), lay))
            return z, S

        return pair_stack_fn

    def run(z_loc, plan, i, last_use=None, moments=None, X="full"):
        return tp_conf.run_confidence_sharded(
            head,
            z_trunk_shard=z_loc,
            layout=lay,
            S_inputs_I=d["S_inputs"],
            S_trunk_I=d["S_trunk"],
            X_pred_L=(d["X"] if X == "full" else None),
            rep_atoms=d["rep_atoms"],
            pair_stack_fn=make_pair_stack_fn(X != "full"),
            asym_id=d["asym"],
            is_ligand=d["is_ligand"],
            rf3=rf3,
            pae=(CFG["pae"]["max_value"], CFG["pae"]["n_bins"]),
            pde=(CFG["pde"]["max_value"], CFG["pde"]["n_bins"]),
            rows=rows,
            plan=plan,
            pass_index=i,
            last_use=last_use,
            moments=moments,
        )

    def same(a, b) -> bool:
        ok = True
        for k in ("plddt_logits", "exp_resolved_logits", "pae", "pde"):
            x, y = a.get(k), b.get(k)
            if (x is None) != (y is None):
                return False
            if x is not None:
                ok = ok and bool(torch.equal(x, y))
        if a.get("tm") is not None:
            ok = ok and all(bool(torch.equal(a["tm"][k], b["tm"][k])) for k in a["tm"])
        return ok

    checks, facts = {}, {}
    z = z_ref.clone()
    plan = H.ZTrunkPlan(z, passes=2, free=False, park=False)
    o0 = run(z, plan, 0)
    plan.end(0)
    o1 = run(z, plan, 1, moments=o0["moments"])
    plan.end(1)
    checks["resident_words"] = list(plan.words) == ["resident", "resident"]
    checks["resident_untouched"] = bool(torch.equal(z, z_ref)) and int(z.untyped_storage().nbytes()) == nbytes
    checks["passes_agree"] = same(o0, o1)
    z = z_ref.clone()
    plan = H.ZTrunkPlan(z, passes=2, free=False, park=True)
    parks0 = int(TP.ParkedStorage.STATS["parked"])
    p0 = run(z, plan, 0)
    checks["parked_released_in_pass0"] = int(z.untyped_storage().nbytes()) == 0 and plan.parked is not None
    plan.end(0)
    checks["parked_live_between_passes"] = plan.parked is not None and int(z.untyped_storage().nbytes()) == 0
    parks1 = int(TP.ParkedStorage.STATS["parked"])
    p1 = run(z, plan, 1, moments=p0["moments"])
    checks["parked_not_reparked"] = int(TP.ParkedStorage.STATS["parked"]) == parks1 and parks1 == parks0 + 1
    plan.end(1)
    checks["parked_consumed_after_last"] = (
        bool(plan.consumed) and plan.parked is None and int(z.untyped_storage().nbytes()) == 0 and bool(plan.closed)
    )
    checks["parked_words"] = [w.split(":")[0] for w in plan.words] == ["parked", "parked"] and all(
        str(w).startswith("parked:host") for w in plan.words
    )
    checks["parked_bitwise"] = same(p0, o0) and same(p1, o1)
    facts["parked_words"], facts["parked_host_gib"] = list(plan.words), plan.host_gib
    z = z_ref.clone()
    plan = H.ZTrunkPlan(z, passes=2, free=True, park=True, name="z_trunk.entry")
    plan.park_now()
    checks["entry_parked_before_pass0"] = int(z.untyped_storage().nbytes()) == 0 and plan.parked is not None
    e0 = run(z, plan, 0)
    plan.end(0)
    e1 = run(z, plan, 1, moments=e0["moments"])
    plan.end(1)
    checks["entry_moments_from_park_bitwise"] = all(
        bool(torch.equal(a, b)) for a, b in zip(e0["moments"], o0["moments"])
    )
    checks["entry_bitwise"] = (
        same(e0, o0) and same(e1, o1) and int(z.untyped_storage().nbytes()) == 0 and bool(plan.consumed)
    )
    z = z_ref.clone()
    plan = H.ZTrunkPlan(z, passes=2, free=True, park=False)
    q0 = run(z, plan, 0)
    plan.end(0)
    q1 = run(z, plan, 1, moments=q0["moments"])
    plan.end(1)
    checks["inplace_words"] = list(plan.words) == ["resident:free_declined:not_last", "inplace"]
    checks["inplace_consumed"] = (
        bool(plan.consumed) and not bool(torch.equal(z, z_ref)) and int(z.untyped_storage().nbytes()) == nbytes
    )
    checks["inplace_bitwise"] = same(q0, o0) and same(q1, o1)
    facts["inplace_words"] = list(plan.words)
    z = z_ref.clone()
    plan = H.ZTrunkPlan(z, passes=2, free=True, park=True)
    b0 = run(z, plan, 0)
    plan.end(0)
    b1 = run(z, plan, 1, moments=b0["moments"])
    plan.end(1)
    checks["both_two_passes_words"] = [w.split(":")[0] for w in plan.words] == ["parked", "parked"]
    checks["both_two_passes_bitwise"] = same(b0, o0) and same(b1, o1)
    z = z_ref.clone()
    plan = H.ZTrunkPlan(z, passes=1, free=True, park=True)
    s0 = run(z, plan, 0)
    plan.end(0)
    checks["both_one_pass_inplace"] = list(plan.words) == ["inplace"] and same(s0, o0)
    z = z_ref.clone().double()
    plan = H.ZTrunkPlan(z, passes=1, free=True, park=True)
    checks["dtype_declined_word"] = plan.decide(0, lead_out=(1,), out_dtype=torch.float32) == "parked"
    plan2 = H.ZTrunkPlan(z, passes=1, free=True, park=False)
    checks["dtype_declined_reason"] = (
        plan2.decide(0, lead_out=(1,), out_dtype=torch.float32) == "resident:free_declined:dtype"
    )
    plan.close()
    plan2.close()
    zb = z_ref.clone().to(torch.bfloat16)
    z = zb.clone()
    plan = H.ZTrunkPlan(z, passes=1, free=True, park=True)
    h0 = run(z, plan, 0)
    checks["bf16_words"] = str(plan.words[0]).startswith("parked:host") and plan.decide(
        0, lead_out=(1,), out_dtype=torch.float32
    ).startswith("parked")
    plan.end(0)
    checks["bf16_consumed"] = bool(plan.consumed) and int(z.untyped_storage().nbytes()) == 0
    z = zb.clone()
    plan = H.ZTrunkPlan(z, passes=1, free=False, park=False)
    h1 = run(z, plan, 0)
    plan.end(0)
    checks["bf16_resident_word"] = list(plan.words) == ["resident"] and bool(torch.equal(z, zb))
    checks["bf16_bitwise"] = same(h0, h1) and h0["plddt_logits"].dtype == torch.float32
    z = zb.clone()
    plan = H.ZTrunkPlan(z, passes=1, free=True, park=False)
    checks["bf16_free_declined"] = (
        plan.decide(0, lead_out=(1,), out_dtype=torch.float32) == "resident:free_declined:dtype"
    )
    plan.close()
    z = z_ref.clone()
    view = z[0]
    plan = H.ZTrunkPlan(z, passes=1, free=True, park=True, name="z_trunk.probe")
    pr = run(z, plan, 0, last_use=False, X=None)
    checks["probe_parked_during"] = int(z.untyped_storage().nbytes()) == 0 and str(plan.words[0]).startswith(
        "parked:host"
    )
    plan.end(0, device_needed_next=True)
    checks["probe_restored_bitwise"] = (
        bool(torch.equal(z, z_ref)) and int(z.untyped_storage().nbytes()) == nbytes and not plan.consumed
    )
    view.add_(1.0)
    checks["probe_views_valid"] = bool(torch.equal(z[0], z_ref[0] + 1.0))
    zr = z_ref.clone()
    pref = run(zr, H.ZTrunkPlan(zr, passes=1, free=False, park=False), 0, last_use=False, X=None)
    checks["probe_bitwise"] = same(pr, pref) and pr["pae"] is None and pr["tm"] is None
    sched = EV.schedule()
    checks["census"] = (
        "conf_ztrunk" in sched
        and "conf_ztrunk_passes" in sched
        and sched.get("conf_pairstack") == "inplace"
        and str(sched.get("conf_ztrunk_pass", "")).startswith("0:")
    )
    facts["census"] = {k: v for k, v in sched.items() if str(k).startswith("conf_ztrunk") or k == "conf_pairstack"}
    bad = torch.tensor([float(sum(1 for v in checks.values() if not v))], dtype=torch.float64)
    D.allreduce_(bad, "sum")
    if r != 0:
        return None
    return {"P": P, "I": I, "checks": checks, "facts": facts, "failed_anywhere": int(bad.item())}


def _run_ztrunk(P, *args):
    from rosettafold3_opt import _core

    launch = _core.load("mem.rowpair.launch")
    return launch.run_sharded(
        P, entry_ztrunk, *args, mode="big", backend="gloo", cpu_ok=True, nccl_timeout_s=180, run_timeout_s=900
    )


CASES = [
    (2, 256, (100, 100, 56), 2, 64, False),
    (2, 301, (120, 121, 60), 2, None, False),
    (3, 203, (90, 70, 43), None, 32, False),
    (3, 256, (128, 96, 32), 1, None, False),
    (2, 256, (100, 100, 56), 2, 64, True),
]


def _run(P, *args):
    from rosettafold3_opt import _core

    launch = _core.load("mem.rowpair.launch")
    return launch.run_sharded(
        P, entry_tpconf, *args, mode="big", backend="gloo", cpu_ok=True, nccl_timeout_s=180, run_timeout_s=900
    )


def _skip_unless_ready():
    import pytest

    if not HAVE_TORCH:
        pytest.skip("torch not importable (required for the CPU logic check)")
    if not _have_core():
        pytest.skip("requires a newer opt_core (mem.rowpair.dist.gather_rows_to_rank0_host not importable)")


try:
    import pytest

    from . import _stubs

    @pytest.mark.parametrize("P,I,chains,ligand_chain,rows,batched", CASES)
    @_stubs.CORE_GLOO_DENIED
    def test_tp_conf_vs_dense(P, I, chains, ligand_chain, rows, batched):
        _skip_unless_ready()
        res = _run(P, I, tuple(chains), ligand_chain, rows, batched)
        print("RESULT " + json.dumps(res, default=str))
        failed = [k for k, v in res["checks"].items() if not v]
        assert not failed, (failed, res["metrics"])

    @pytest.mark.parametrize("P,batched", [(2, False), (3, False), (2, True)])
    @_stubs.CORE_GLOO_DENIED
    def test_ztrunk_plan_forms(P, batched):
        _skip_unless_ready()
        res = _run_ztrunk(P, 256, (100, 100, 56), 2, 64, batched)
        print("RESULT " + json.dumps(res, default=str))
        failed = [k for k, v in res["checks"].items() if not v]
        assert not failed and res["failed_anywhere"] == 0, (failed, res["facts"])

    def test_p1_refused_by_name():
        _skip_unless_ready()
        import torch  # noqa: F811
        from rosettafold3_opt import _core, tp_conf

        RP = _core.load("mem.rowpair")
        D = _core.load("mem.rowpair.dist")
        d, mods = synthetic(64, (40, 24), 1)
        AH, MU, ME, PE = mods
        lay = D.Layout(64, 1, 0, 1)
        H = _core.load("mem.rowpair.heads")
        with pytest.raises(RP.RowpairRefused) as ei:
            tp_conf.run_confidence_sharded(
                d["head"],
                z_trunk_shard=d["Z"],
                layout=lay,
                S_inputs_I=d["S_inputs"],
                S_trunk_I=d["S_trunk"],
                X_pred_L=d["X"],
                rep_atoms=d["rep_atoms"],
                pair_stack_fn=lambda z, s: (z, s),
                asym_id=d["asym"],
                is_ligand=d["is_ligand"],
                rf3=tp_conf.RF3Fns(MU.find_bin_midpoints, MU.unbin_logits, AH.discretize_distance_matrix),
                plan=H.ZTrunkPlan(d["Z"], passes=1, free=False, park=False),
            )
        assert "requires n_gpu > 1" in str(ei.value), str(ei.value)
        print("RESULT " + json.dumps({"case": "p1_refusal", "reason": str(ei.value)}))

    def test_p1_stock_branch_unchanged():
        _skip_unless_ready()
        d, mods = synthetic(48, (30, 18), 1)
        ref = dense_reference(d, mods)
        assert tuple(ref["out"]["pae_logits"].shape) == (1, 48, 48, 64)
        h = d["head"]
        assert (
            h.use_af3_style_binning_and_final_layer_norms
            and not h.use_Cb_distances
            and not h.layer_norm_along_feature_dimension
        )

    def test_compile_on_expected_restores_unbin_on_error():
        _skip_unless_ready()
        from rosettafold3_opt import tp_conf

        AH, MU, ME, PE = load_rf3()

        def boom(*a, **k):
            raise RuntimeError("inner")

        with pytest.raises(RuntimeError):
            tp_conf.compile_on_expected(PE, None, None, None, compile_fn=boom)
        assert PE.unbin_logits is MU.unbin_logits
except ImportError:  # Without pytest, the __main__ runner still works.
    pass


if __name__ == "__main__":
    fails, ran = [], 0
    t_all = time.monotonic()
    for case in CASES:
        ran += 1
        t0 = time.monotonic()
        try:
            res = _run(case[0], *case[1:])
            print("RESULT " + json.dumps(res, default=str), flush=True)
            bad = [k for k, v in res["checks"].items() if not v]
            if bad:
                raise AssertionError(f"failed checks: {bad}")
            print(f"PASS case={case} ({time.monotonic() - t0:.1f}s)", flush=True)
        except Exception as e:  # noqa: BLE001
            fails.append((case, repr(e)))
            print(f"FAIL case={case}: {e!r}", flush=True)
    print(f"SUMMARY ran={ran} failed={len(fails)} wall={time.monotonic() - t_all:.1f}s", flush=True)
    sys.exit(1 if fails else 0)
