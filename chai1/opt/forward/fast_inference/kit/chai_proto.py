"""Shared helpers for running Chai-1 inference."""

import functools, os, time, shutil, subprocess
from pathlib import Path
from urllib.parse import unquote


def apply_deterministic_mode():
    mode = os.environ.get("CHAI_DETERMINISTIC", "0")
    if mode in ("0", "", None):
        return "off"
    import torch

    # Disable JIT profiling before any scripted module runs, so the traced ESM model is bitwise
    # reproducible across calls.
    if os.environ.get("CHAI_JIT_PROFILING_OFF", "1") != "0":
        torch._C._jit_set_profiling_mode(False)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=(mode == "warn"))
    return mode


RUN_KW = dict(
    use_esm_embeddings=True,
    use_msa_server=False,
    msa_server_url="https://api.colabfold.com",
    constraint_path=None,
    use_templates_server=False,
    template_hits_path=None,
    recycle_msa_subsample=0,
    num_trunk_recycles=3,
    num_diffn_timesteps=200,
    num_diffn_samples=1,
    num_trunk_samples=1,
    device="cuda:0",
    low_memory=False,
)


def log(*a):
    print(time.strftime("[%H:%M:%S]", time.gmtime()), *a, flush=True)


def fasta_spec(fasta_path, uid=None):
    uid = uid or Path(fasta_path).stem
    return dict(uid=uid, key=uid, fasta_src=str(fasta_path))


def input_spec(uid):
    """Build an input spec from 'fasta:<path>' or a .fasta or .fa path."""
    u = str(uid)
    if u.startswith("fasta:"):
        return fasta_spec(unquote(u[len("fasta:") :]))
    if u.endswith((".fasta", ".fa")):
        return fasta_spec(u)
    raise SystemExit(f"unknown input id {uid!r}: pass a FASTA as 'fasta:<path>' or a .fasta / .fa path")


def write_fasta(spec, path):
    shutil.copyfile(spec["fasta_src"], path)
    return path


def ensure_msa_pqt(spec, msa_dir):
    msa_dir = Path(msa_dir).absolute()
    msa_dir.mkdir(exist_ok=True, parents=True)
    return msa_dir


@functools.cache
def rotates(fasta):
    """Return whether chai-lab randomly rotates any residue."""
    from chai_lab.data.dataset.inference_dataset import raw_inputs_to_entitites_data, read_inputs
    from chai_lab.data.residue_constants import standard_residue_pdb_codes

    return any(
        r.name not in standard_residue_pdb_codes and r.smiles is None
        for entity in raw_inputs_to_entitites_data(read_inputs(fasta))
        for r in entity.residues
    )


def rotate_anew(context, fasta):
    """Redraw the random rotations chai-lab would apply if it rebuilt the features now."""
    import torch
    from chai_lab import chai1

    s, ligand = context.structure_context, chai1.EntityType.LIGAND.value
    if chains := chai1.load_chains_from_raw([x for x in chai1.read_inputs(fasta) if x.entity_type != ligand]):
        atoms = s.token_entity_type[s.atom_token_index] != ligand
        s.atom_ref_pos[atoms] = s.atom_gt_coords[atoms] = torch.cat(
            [chain.structure_context.atom_ref_pos for chain in chains]
        )


def env_report():
    import torch, chai_lab

    rep = dict(
        chai_lab=getattr(chai_lab, "__version__", "?"),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        gpu=torch.cuda.get_device_name(0),
        allow_tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
        allow_tf32_cudnn=torch.backends.cudnn.allow_tf32,
        float32_matmul_precision=torch.get_float32_matmul_precision(),
        cudnn_benchmark=torch.backends.cudnn.benchmark,
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        flash_sdp=torch.backends.cuda.flash_sdp_enabled(),
        mem_efficient_sdp=torch.backends.cuda.mem_efficient_sdp_enabled(),
        math_sdp=torch.backends.cuda.math_sdp_enabled(),
    )
    try:
        rep["nvidia_smi"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,clocks.max.sm", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout.strip()
    except Exception as e:
        rep["nvidia_smi"] = repr(e)
    try:
        rep["cpu"] = [l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0]
        fl = [l for l in open("/proc/cpuinfo") if l.startswith("flags")][0]
        rep["cpu_flags"] = sorted(
            {f for f in ("avx2", "avx512f", "avx512_bf16", "amx_tile", "amx_bf16") if f" {f}" in fl}
        )
        rep["ncpu"] = os.cpu_count()
    except Exception:
        pass
    return rep


def finite(cand):
    """Return whether a prediction's scores and coordinates are all finite."""
    import math, re

    bad_atom = re.compile(rb"\n(?:ATOM|HETATM) .* -?(?:nan|inf)\s")
    return math.isfinite(cand.plddt.max() + cand.pae.max() + cand.pde.max()) and not any(
        bad_atom.search(Path(cif).read_bytes()) for cif in cand.cif_paths
    )


def save_seed_outputs(cand, od, sd):
    """Copy the first sample's CIF and scores into `sd`, and return a score summary."""
    import numpy as np

    cif = Path(cand.cif_paths[0])
    npz = cif.parent / "scores.model_idx_0.npz"
    sd = Path(sd) / cif.parent.relative_to(od)
    sd.mkdir(parents=True, exist_ok=True)
    # Exclusive create fails if another run is saving or has saved this seed.
    with open(sd / "pred.model_idx_0.cif", "xb") as file:
        file.write(cif.read_bytes())
    if npz.exists():
        shutil.copyfile(npz, sd / "scores.model_idx_0.npz")
    sc = dict(np.load(npz)) if npz.exists() else {}
    row = dict(
        iptm=float(np.asarray(sc.get("iptm", np.nan)).ravel()[0]),
        ptm=float(np.asarray(sc.get("ptm", np.nan)).ravel()[0]),
        aggregate_score=float(np.asarray(sc.get("aggregate_score", np.nan)).ravel()[0]),
        has_inter_chain_clashes=(
            bool(np.asarray(sc["has_inter_chain_clashes"]).ravel()[0]) if "has_inter_chain_clashes" in sc else None
        ),
        pae_shape=list(cand.pae[0].shape),
    )
    pcp = sc.get("per_chain_pair_iptm")
    if pcp is not None:
        row["per_chain_pair_iptm"] = np.asarray(pcp).squeeze().tolist()
    return row
