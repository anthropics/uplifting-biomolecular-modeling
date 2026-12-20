import json

"""Stubs for CPU tests that run without a GPU, torch or the upstream checkout."""
import os
import sys

H100 = {"name": "NVIDIA H100 80GB HBM3", "mem_gib": 79.6, "cc": "9.0", "sm": "sm90", "source": "stub"}
H100NVL = {"name": "NVIDIA H100 NVL", "mem_gib": 93.6, "cc": "9.0", "sm": "sm90", "source": "stub"}
H200 = {"name": "NVIDIA H200", "mem_gib": 140.5, "cc": "9.0", "sm": "sm90", "source": "stub"}
A100 = {"name": "NVIDIA A100-SXM4-80GB", "mem_gib": 79.6, "cc": "8.0", "sm": "sm80", "source": "stub"}
L40S = {"name": "NVIDIA L40S", "mem_gib": 45.0, "cc": "8.9", "sm": "sm89", "source": "stub"}
B200 = {"name": "NVIDIA B200", "mem_gib": 179.0, "cc": "10.0", "sm": "sm100", "source": "stub"}
STACK_OF_RECORD = {"torch": "2.4.0", "dgl": "2.4.0+cu124", "triton": "3.0.0"}
TOOLS = {"python": sys.executable, "mps_control": None}


def good_box(
    monkeypatch, gpu=None, tools=None, pins_bad=None, rfd="/opt/rfd", weights="/models/rfdiffusion", versions=None
):
    """Patch `stack` and environment variables to simulate a working, pinned setup."""
    from rfdiffusion1_opt import stack

    g = dict(H100 if gpu is None else gpu)
    vers = dict(STACK_OF_RECORD, **(versions or {}))
    monkeypatch.setattr(stack, "gpu_probe", lambda: dict(g))
    monkeypatch.setattr(stack, "tools", lambda: dict(TOOLS if tools is None else tools))
    monkeypatch.setattr(stack, "dist_version", lambda name: vers.get(name))
    monkeypatch.setattr(stack, "upstream_version", lambda: "1.1.0")
    detail = {
        "checkout": {
            "root": rfd,
            "pinned": not pins_bad,
            "git_head": "86507b6538f51fce57b5a72477165f03999ed7ae",
            "files_checked": 75,
            "files_differ": [],
            "files_missing": [],
        },
        "stack": {
            "torch": {"installed": vers.get("torch"), "pinned": "2.4.0", "ok": True},
            "dgl": {"installed": vers.get("dgl"), "pinned": "2.4.0+cu124", "ok": True},
        },
    }
    monkeypatch.setattr(stack, "check_pins", lambda stack=True, root=None: (list(pins_bad or []), detail))
    monkeypatch.setattr(stack, "rfd_root", lambda: rfd)
    monkeypatch.setenv("WEIGHTS", weights)
    monkeypatch.delenv("RFDIFFUSION1_OPT", raising=False)
    monkeypatch.delenv("RFDIFFUSION1_OPT_FORCE", raising=False)
    monkeypatch.delenv("MODEL_OPT_TARGET_GPU", raising=False)
    monkeypatch.delenv("NVIDIA_TF32_OVERRIDE", raising=False)
    return g


def write_case_outputs(
    out_dir: str, case: str, indices, traj: bool = False, seed: bytes = b"", prefix: str = None
) -> str:
    import pickle

    prefix = os.path.abspath(prefix) if prefix else os.path.join(out_dir, case, "des")
    d, base = os.path.dirname(prefix), os.path.basename(prefix)
    os.makedirs(os.path.join(d, "traj") if traj else d, exist_ok=True)
    for i in indices:
        open(f"{prefix}_{i}.pdb", "wb").write(b"ATOM " + seed + str(i).encode() + b"\n")
        trb = {
            "config": {
                "inference": {"output_prefix": prefix, "design_startnum": indices[0], "num_designs": len(indices)},
                "diffuser": {"T": 50},
            },
            "plddt": [0.5 + 0.001 * i],
            "time": 1.0 + i,
            "device": "cuda:0",
            "con_hal_idx0": [1, 2, 3],
        }
        pickle.dump(trb, open(f"{prefix}_{i}.trb", "wb"))
        if traj:
            for kind in ("Xt-1", "pX0"):
                open(os.path.join(d, "traj", f"{base}_{i}_{kind}_traj.pdb"), "wb").write(
                    b"MODEL " + seed + kind.encode() + b"\n"
                )
    return d


EXACT_EVIDENCE = (
    "print('Optimization C1 (cached constants) enabled:', ['chain_breaks']); print('Optimization P (faster "
    "preprocessing) enabled: True'); print('Optimization E_einsum (faster einsum) enabled: {}'); "
    "print('Optimization W1 (CUDA graphs) enabled: True'); print('Optimization IO1 (faster PDB writer) "
    "enabled: True'); print('[rfdiffusion1-opt.driver_run] PDBIO_FINAL ' + json.dumps(dict(armed=True, "
    "n_calls=3, n_verified=2, n_mismatch=0, verified_keys=['writepdb(...)', 'writepdb_multi(...)'], "
    "mismatches=[], seconds=0.1)))"
)
FULLGRAPH_OK = {"n_replay": 3, "n_capture": 2, "capture_errors": [], "eager_fallback_calls": 0}
PRECISION_FP32 = {
    "param_dtype": "torch.float32",
    "allow_tf32_matmul": False,
    "cudnn_tf32": False,
    "autocast_enabled": False,
}
PRECISION_TF32 = dict(PRECISION_FP32, allow_tf32_matmul=True, cudnn_tf32=True)
WRITE_TIMINGS = (
    "def write_timings(out, tag, cases, precision, **final):\n"
    "    json.dump(dict(final, cases=[{'case': c['name'], 'precision': precision} for c in cases]), "
    "open(os.path.join(out, tag + '_timings.json'), 'w'))\n"
)


def fake_driver_source(
    evidence: str = EXACT_EVIDENCE,
    final: str = "fullgraph_final=FULLGRAPH_OK",
    precision: str = "PRECISION_FP32",
    extra: str = "",
) -> str:
    """Return the source of a fake driver that writes the cases' outputs and timings."""
    return (
        "import sys, os, json\n"
        "a = sys.argv[1:]; out = a[a.index('--out')+1]; tag = a[a.index('--tag')+1]; cases = "
        "json.load(open(a[a.index('--cases')+1]))\n" + evidence + "\n"
        "sys.path.insert(0, os.environ['STUBS']); from _stubs import write_case_outputs, FULLGRAPH_OK, "
        "PRECISION_FP32, PRECISION_TF32\n"
        + WRITE_TIMINGS
        + "for c in cases: write_case_outputs(out, c['name'], list(range(c.get('startnum', 0), c.get('startnum', "
        "0) + int(os.environ.get('N_OUT', c['num_designs'])))), traj=('--no-traj' in a and "
        "a[a.index('--no-traj')+1] == '0'), prefix=c.get('prefix'))\n"
        f"write_timings(out, tag, cases, {precision}, {final})\n" + extra
    )


def core_home() -> str:
    import opt_core

    return os.path.dirname(os.path.dirname(os.path.abspath(opt_core.__file__)))


def pkg_pythonpath(*extra: str) -> str:
    from rfdiffusion1_opt import stack

    return os.pathsep.join([os.path.join(stack.tree_root(), "opt"), core_home(), *[str(e) for e in extra]])
