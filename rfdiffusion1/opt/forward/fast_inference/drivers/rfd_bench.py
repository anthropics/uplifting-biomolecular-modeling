#!/usr/bin/env python
# Parts are from RFdiffusion's scripts/run_inference.py and inference/model_runners.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-11): runs many cases, with optimizations.
"""Reproduce scripts/run_inference.py's design loop with the model kept resident across cases.
Uses upstream's sampler, per-design seeding, inference.cautious skip and output files. Per-design
records go to <out>/<tag>_timings.json."""

import argparse, atexit, json, os, sys, time, pickle, subprocess
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--cases", required=True, help="json list of cases")
p.add_argument("--out", required=True)
p.add_argument("--rfd-root", default="/opt/rfd")
p.add_argument("--weights", default="/weights")
p.add_argument("--tag", default="run")
p.add_argument("--tf32", type=int, default=0, help="allow TF32 matrix multiplication, which changes the results")
p.add_argument("--no-traj", type=int, default=1, help="don't write trajectory files")
p.add_argument("--fastpath", default="", help="constants to cache, separated by commas (chain_breaks,full_graph,rbf,msa_index)")
p.add_argument("--fullgraph", type=int, default=0, help="W1: run most of the network as CUDA graphs")
p.add_argument("--triton-ln", type=int, default=0, help="K2: use a Triton LayerNorm, which changes the results")
p.add_argument("--einsum-route", type=int, default=0, help="E_einsum: use torch.einsum for two operations")
p.add_argument("--prep", type=int, default=0, help="P: use faster preprocessing")
args = p.parse_args()

os.makedirs(args.out, exist_ok=True)
sys.path.insert(0, os.path.join(args.rfd_root, "scripts"))  # Same import path as upstream's run_inference.py.
os.environ.setdefault("DGLBACKEND", "pytorch")

import torch

torch.backends.cuda.matmul.allow_tf32 = bool(args.tf32) or os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") == "1"
torch.backends.cudnn.allow_tf32 = bool(args.tf32)


def gpu_name():
    try:
        return torch.cuda.get_device_name(0)
    except Exception:
        return "none"


def nvsmi():
    try:
        return subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,clocks.max.sm,power.limit",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=20,
        ).stdout.strip()
    except Exception as e:
        return f"nvidia-smi failed: {e}"


manifest = dict(
    tag=args.tag,
    fastpath=args.fastpath,
    fullgraph=bool(getattr(args, "fullgraph", 0)),
    prep=bool(getattr(args, "prep", 0)),
    triton_ln=bool(getattr(args, "triton_ln", 0)),
    einsum_route=bool(getattr(args, "einsum_route", 0)),
    env_levers={
        k: os.environ.get(k)
        for k in [
            "RFD_FG_HEADS",
            "RFD_FG_MAX_GENERATIONS",
            "RFD_PREP",
            "RFD_TRITON_LN_MIN_NUMEL",
            "CUDA_MPS_PIPE_DIRECTORY",
        ]
    },
    gpu_name=gpu_name(),
    nvidia_smi=nvsmi(),
    torch=torch.__version__,
    cuda=torch.version.cuda,
    tf32=bool(args.tf32),
    start_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
)
try:
    import dgl

    manifest["dgl"] = dgl.__version__
except Exception as e:
    manifest["dgl"] = f"import failed: {e}"
print(json.dumps(manifest, indent=1), flush=True)


cases = json.load(open(args.cases))

import logging

logging.basicConfig(level=logging.INFO)
from omegaconf import OmegaConf
from hydra import compose, initialize_config_dir
from rfdiffusion.inference import utils as iu
from rfdiffusion.util import writepdb_multi, writepdb
from rfdiffusion.kinematics import xyz_to_t2d
import random
from rfdiffusion1_opt import pdbio

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rfd_warn

rfd_warn.stop_if_ignored(rfd_warn.OVERWRITTEN)
rfd_warn.of_replaced_code()
FAST = []
if args.fullgraph and not args.fastpath:
    args.fastpath = 'chain_breaks,full_graph,rbf,msa_index'
if args.fullgraph and 'msa_index' not in args.fastpath:
    args.fastpath += ',msa_index'
if args.fastpath:
    import rfd_fastpath

    FAST = rfd_fastpath.apply(set(args.fastpath.split(',')))
    print('Optimization C1 (cached constants) enabled:', FAST, flush=True)
if args.tf32:
    import rfd_tf32

    rfd_tf32.spare_coordinates()


def make_deterministic(seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def build_conf(c, out_prefix):
    ov = [
        f"inference.input_pdb={c['pdb']}",
        f"inference.output_prefix={out_prefix}",
        f"inference.model_directory_path={args.weights}",
        f"inference.num_designs={c['num_designs']}",
        f"contigmap.contigs={c['contigs']}",
        f"ppi.hotspot_res={c['hotspots']}",
        "inference.deterministic=True",
        f"inference.write_trajectory={not bool(args.no_traj)}",
        "inference.cautious=False",
    ]
    if c.get("ckpt"):
        ov.append(f"inference.ckpt_override_path={args.weights}/{c['ckpt']}")
    with initialize_config_dir(config_dir=f"{args.rfd_root}/config/inference", version_base=None):
        conf = compose(config_name="base", overrides=ov)
    return conf


atexit.register(rfd_warn.of_replaced_code)  # Check again even after an error, since finished designs are kept.
results = dict(manifest=manifest, cases=[])
sampler = None
for ci, c in enumerate(cases):
    cname = c["name"]
    out_prefix = (
        os.path.join(os.getcwd(), c["prefix"])
        if c.get("prefix")
        else os.path.join(os.path.abspath(args.out), cname, "des")
    )
    os.makedirs(os.path.dirname(out_prefix), exist_ok=True)
    conf = build_conf(c, out_prefix)
    torch.cuda.synchronize()
    if sampler is None:
        sampler = iu.sampler_selector(conf)  # Load the checkpoint and build the model on the first case.
        init_kind = "cold_model_load"
        rfd_warn.stop_if_ignored(["Sampler._preprocess"])
        if args.einsum_route:
            import rfd_einsum

            print("Optimization E_einsum (faster einsum) enabled:", rfd_einsum.apply(), flush=True)
        if args.fullgraph:
            import rfd_fullgraph

            ok, why = rfd_fullgraph.supported()
            if not ok:
                print("REFUSED: CUDA graphs are unavailable:", why, "Use --mode off.", flush=True)
                sys.exit(3)
            print("Optimization W1 (CUDA graphs) enabled:", rfd_fullgraph.apply(sampler.model), flush=True)
        if args.prep:
            import rfd_prep

            print("Optimization P (faster preprocessing) enabled:", rfd_prep.apply(sampler), flush=True)
        if args.triton_ln:
            import rfd_layernorm

            print("Optimization K2 (Triton LayerNorm) enabled:", rfd_layernorm.apply(), flush=True)
    else:
        # Reinitialize the target and contigs, keeping the model unless ckpt_override_path changes.
        sampler.initialize(conf)
        init_kind = "reinit"
    torch.cuda.synchronize()
    prec = dict(
        param_dtype=str(next(sampler.model.parameters()).dtype),
        allow_tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
        cudnn_tf32=torch.backends.cudnn.allow_tf32,
        autocast_enabled=torch.is_autocast_enabled(),
    )
    case_res = dict(
        case=cname, cfg=c, init_kind=init_kind, precision=prec, ckpt=sampler.ckpt_path, designs=[], skipped_existing=[]
    )
    print(f"[{cname}] Using checkpoint {sampler.ckpt_path}", flush=True)
    layers = None
    for i_des in range(c.get("startnum", 0), c.get("startnum", 0) + c["num_designs"]):
        # Seed per design only under inference.deterministic, as upstream does.
        if sampler.inf_conf.deterministic:
            make_deterministic(i_des)
        try:
            os.kill(int(os.environ.get("KIT_CALLER_PID", 0)), 0)  # Signal 0 only tests that the process exists.
        except ProcessLookupError:
            sys.exit("Stopping, because the command that started this run has ended.")
        out_pdb = f"{out_prefix}_{i_des}.pdb"
        if sampler.inf_conf.cautious and os.path.exists(out_pdb):
            print(f"[{cname}] (cautious mode) Skipping this design because {out_pdb} already exists.", flush=True)
            case_res["skipped_existing"].append(i_des)
            continue
        torch.cuda.synchronize()
        d0 = time.time()  # Time elapsed from here is saved in the .trb file.
        x_init, seq_init = sampler.sample_init()
        torch.cuda.synchronize()
        L = seq_init.shape[0]
        if not layers:
            rfd_warn.stop_if_ignored(model=sampler.model)
            layers = rfd_warn.frozen_state(sampler.model)
            atexit.register(rfd_warn.of_changed_layers, sampler.model, layers)
        rfd_warn.of_missing_atoms(sampler)
        if L > 1000:
            rfd_warn.show_once("WARNING: a design is very large.")
        denoised_xyz_stack, px0_xyz_stack, seq_stack, plddt_stack = [], [], [], []
        x_t = torch.clone(x_init)
        seq_t = torch.clone(seq_init)
        ts = list(range(int(sampler.t_step_input), sampler.inf_conf.final_step - 1, -1))
        for si, t in enumerate(ts):
            if not rfd_warn.is_upstream_step(getattr(sampler.sample_step, "__code__", None)):  # A user's own step.
                with sampler.model.register_forward_pre_hook(rfd_warn.only_from_upstream_step):
                    px0, x_t, seq_t, plddt = sampler.sample_step(
                        t=t, x_t=x_t, seq_init=seq_t, final_step=sampler.inf_conf.final_step
                    )
                px0_xyz_stack.append(px0)
                denoised_xyz_stack.append(x_t)
                seq_stack.append(seq_t)
                plddt_stack.append(plddt[0])
                continue
            # Follows SelfConditioning.sample_step with the same operations in the same order,
            # except for the symmetry steps.
            msa_masked, msa_full, seq_in, xt_in, idx_pdb, t1d, t2d, xyz_t, alpha_t = sampler._preprocess(seq_t, x_t, t)
            B, N, Lx = xyz_t.shape[:3]
            if (t < sampler.diffuser.T) and (t != sampler.diffuser_conf.partial_T):
                zeros = torch.zeros(B, 1, Lx, 24, 3).float().to(xyz_t.device)
                xyz_t = torch.cat((sampler.prev_pred.unsqueeze(1), zeros), dim=-2)
                t2d_44 = xyz_to_t2d(xyz_t)
            else:
                xyz_t = torch.zeros_like(xyz_t)
                t2d_44 = torch.zeros_like(t2d[..., :44])
            t2d[..., :44] = t2d_44
            with torch.no_grad():
                msa_prev, pair_prev, px0, state_prev, alpha, logits, plddt = sampler.model(
                    msa_masked,
                    msa_full,
                    seq_in,
                    xt_in,
                    idx_pdb,
                    t1d=t1d,
                    t2d=t2d,
                    xyz_t=xyz_t,
                    alpha_t=alpha_t,
                    msa_prev=None,
                    pair_prev=None,
                    state_prev=None,
                    t=torch.tensor(t),
                    return_infer=True,
                    motif_mask=sampler.diffusion_mask.squeeze().to(sampler.device),
                    cyclic_reses=sampler.cyclic_reses,
                )
            sampler.prev_pred = torch.clone(px0)
            _, px0 = sampler.allatom(torch.argmax(seq_in, dim=-1), px0, alpha)
            px0 = px0.squeeze()[:, :14]
            seq_t_1 = torch.clone(seq_t)
            if t > sampler.inf_conf.final_step:
                x_t_1, px0 = sampler.denoiser.get_next_pose(
                    xt=x_t,
                    px0=px0,
                    t=t,
                    diffusion_mask=sampler.mask_str.squeeze(),
                    align_motif=sampler.inf_conf.align_motif,
                    include_motif_sidechains=sampler.preprocess_conf.motif_sidechain_input,
                )
            else:
                x_t_1 = torch.clone(px0).to(x_t.device)
                px0 = px0.to(x_t.device)
            px0_c, x_t, seq_t, plddt_c = px0, x_t_1, seq_t_1, plddt
            torch.cuda.synchronize()
            px0_xyz_stack.append(px0_c)
            denoised_xyz_stack.append(x_t)
            seq_stack.append(seq_t)
            plddt_stack.append(plddt_c[0])
        # Write outputs as run_inference.py does.
        denoised_xyz_stack = torch.flip(torch.stack(denoised_xyz_stack), [0])
        px0_xyz_stack = torch.flip(torch.stack(px0_xyz_stack), [0])
        plddt_stack = torch.stack(plddt_stack)
        final_seq = torch.where(torch.argmax(seq_init, dim=-1) == 21, 7, torch.argmax(seq_init, dim=-1))
        bfacts = torch.ones_like(final_seq.squeeze())
        bfacts[torch.where(torch.argmax(seq_init, dim=-1) == 21, True, False)] = 0
        # Rename the .pdb into place last, since resumed runs skip designs whose .pdb exists.
        unfinished = f"{out_pdb}.{os.urandom(4).hex()}~"
        writepdb(
            unfinished,
            denoised_xyz_stack[0, :, :4],
            final_seq,
            sampler.binderlen,
            chain_idx=sampler.chain_idx,
            bfacts=bfacts,
            idx_pdb=sampler.idx_pdb,
        )
        trb = dict(
            config=OmegaConf.to_container(sampler._conf, resolve=True),
            plddt=plddt_stack.cpu().numpy(),
            device=gpu_name(),
            time=time.time() - d0,
        )
        if hasattr(sampler, "contig_map"):
            for key, value in sampler.contig_map.get_mappings().items():
                trb[key] = value
        if sampler.inf_conf.write_trajectory:
            traj_prefix = os.path.dirname(out_prefix) + "/traj/" + os.path.basename(out_prefix)
            os.makedirs(os.path.dirname(traj_prefix), exist_ok=True)
            writepdb_multi(
                f"{traj_prefix}_{i_des}_Xt-1_traj.pdb",
                denoised_xyz_stack,
                bfacts,
                final_seq.squeeze(),
                use_hydrogens=False,
                backbone_only=False,
                chain_ids=sampler.chain_idx,
            )
            writepdb_multi(
                f"{traj_prefix}_{i_des}_pX0_traj.pdb",
                px0_xyz_stack,
                bfacts,
                final_seq.squeeze(),
                use_hydrogens=False,
                backbone_only=False,
                chain_ids=sampler.chain_idx,
            )
        with open(f"{out_prefix}_{i_des}.trb", "wb") as f_out:
            pickle.dump(trb, f_out)
        pdbio.move(unfinished, out_pdb)
        drow = dict(
            i_des=i_des,
            L=int(L),
            binderlen=int(sampler.binderlen),
            n_steps=len(ts),
            pdb=os.path.relpath(out_pdb, args.out),
        )
        if args.fullgraph:
            drow["fullgraph"] = rfd_fullgraph.stats()
        if args.prep:
            drow["prep"] = rfd_prep.stats()
        case_res["designs"].append(drow)
        print(f"[{cname}] Wrote {drow['pdb']} ({L} residues, {len(ts)} steps)", flush=True)
    results["cases"].append(case_res)
    json.dump(results, open(os.path.join(args.out, f"{args.tag}_timings.json"), "w"), indent=1)
if args.fullgraph:
    results["fullgraph_final"] = rfd_fullgraph.stats()
    print("FGSTATS_FINAL", args.tag, json.dumps(results["fullgraph_final"]), flush=True)
if args.prep:
    results["prep_final"] = rfd_prep.stats()
if args.triton_ln:
    results["triton_ln_final"] = rfd_layernorm.stats()
if args.einsum_route:
    results["einsum_route_final"] = rfd_einsum.stats()
json.dump(results, open(os.path.join(args.out, f"{args.tag}_timings.json"), "w"), indent=1)
print("DONE", flush=True)
