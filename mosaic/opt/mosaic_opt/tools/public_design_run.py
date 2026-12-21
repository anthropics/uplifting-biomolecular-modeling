#!/usr/bin/env python
"""Run one Boltz-2 binder hallucination design.

The target defaults to barstar (PDB 1BRS chain D). No MSA server is contacted. Optimizations are off
by default. Unlike the upstream notebook, design random keys derive from --seed. The --features-in
npz comes from --features-out of a run of the same shape.

Recipe = escalante-bio/mosaic examples/boltz_notebook.py @ 70fec525.
"""

import argparse, hashlib, json, os, re, subprocess, sys, time, traceback
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--tag", required=True)
p.add_argument("--out", default="out")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--binder-length", type=int, default=80)
p.add_argument("--target-copies", type=int, default=1)
p.add_argument("--weights", default="torch", choices=["torch", "fastinit"])
p.add_argument("--levers", default="", help="Model optimizations to use, as MODE[+ID[=SETTING],...], such as fast or exact+E1. Default is none.")
p.add_argument("--features-in", default=None)
p.add_argument("--features-sha", default=None)
p.add_argument("--features-out", default=None)
p.add_argument("--steps1", type=int, default=75)
p.add_argument("--steps2", type=int, default=50)
p.add_argument(
    "--target-fasta", default=None, help="FASTA file with one target sequence. Default is the example target, barstar."
)
p.add_argument("--first-record", action="store_true", help="Use the first sequence of a FASTA file that has several.")
p.add_argument(
    "--epitope",
    default=None,
    help="Target residues that the binder should contact, numbered from 1, such as 12,15,40-48.",
)
p.add_argument(
    "--msa",
    default=None,
    help="The target's alignment (.a3m or Boltz .csv), used for every copy. Default is no alignment.",
)
args = p.parse_args()
OUT = Path(args.out) / args.tag
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import recipe  # noqa: E402

recipe.keep_finished(OUT)
L = args.binder_length
try:  # Record invalid inputs in results.json instead of raising a traceback.
    TARGET = recipe.target(
        fasta=args.target_fasta, copies=args.target_copies, msa=args.msa, first_record=args.first_record
    )
    EPITOPE = recipe.epitope(args.epitope, TARGET) if args.epitope is not None else None
    STAGES = recipe.stages(args.steps1, args.steps2)
except recipe.RecipeError as _e:
    json.dump(
        {
            "manifest": {"tag": args.tag, "args": vars(args)},
            "run": None,
            "status": "error",
            "error": f"inputs_refused: {_e}",
        },
        open(OUT / "results.json", "w"),
        indent=2,
        default=str,
    )
    print(f"[run] {args.tag} inputs_refused: {_e}", flush=True)
    print(f"[run] {args.tag} done in {time.time() - T0:.0f}s status=error", flush=True)
    sys.exit(1)
for _line in recipe.input_lines(TARGET, EPITOPE):
    print(_line, flush=True)


def sha256_file(pth, block=1 << 24):
    h = hashlib.sha256()
    with open(pth, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def sha16(arr):
    import numpy as _np

    return hashlib.sha256(_np.ascontiguousarray(_np.asarray(arr, dtype=_np.float32)).tobytes()).hexdigest()[:16]


def host_class():
    info = {"vendor": "", "model_name": "", "family": "", "model": ""}
    flags = set()
    try:
        for line in open("/proc/cpuinfo"):
            k = line.split(":", 1)[0].strip()
            v = line.split(":", 1)[1].strip() if ":" in line else ""
            if k == "vendor_id" and not info["vendor"]:
                info["vendor"] = v
            elif k == "model name" and not info["model_name"]:
                info["model_name"] = v
            elif k == "cpu family" and not info["family"]:
                info["family"] = v
            elif k == "model" and not info["model"]:
                info["model"] = v
            elif k == "flags" and not flags:
                flags = set(v.split())
    except Exception:
        pass
    isa = [
        f
        for f in ["avx512f", "avx512_fp16", "amx_tile", "amx_bf16", "amx_int8", "avx512_bf16", "avx_vnni"]
        if f in flags
    ]
    try:
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=20,
        ).stdout.strip()
    except Exception as e:
        smi = f"nvidia-smi unavailable ({e})"
    return {"gpu_nvidia_smi": smi, "cpu": info, "isa": "+".join(isa) if isa else "no-avx512", "ncpu": os.cpu_count()}


def identity_key():
    fl = os.environ.get("XLA_FLAGS", "")
    info = {"xla_flags": fl, "jax_compilation_cache_dir": os.environ.get("JAX_COMPILATION_CACHE_DIR", "")}
    for k in ["--xla_gpu_dump_autotune_results_to", "--xla_gpu_load_autotune_results_from"]:
        m = re.search(k + r"=(\S+)", fl)
        if m:
            pth = m.group(1)
            info[k.strip("-")] = pth
            if os.path.exists(pth):
                info[k.strip("-") + "_sha256"] = sha256_file(pth)
    cd = info["jax_compilation_cache_dir"]
    if cd and os.path.isdir(cd):
        names = sorted(os.listdir(cd))
        info["jax_cache_n_entries"] = len(names)
        info["jax_cache_listing_sha16"] = hashlib.sha256("\n".join(names).encode()).hexdigest()[:16]
    return info


manifest = {
    "tag": args.tag,
    "args": vars(args),
    "recipe": (
        f"examples/boltz_notebook.py ({STAGES[0]['n_steps']}+{STAGES[1]['n_steps']} {recipe.STAGE_CALL}, Boltz2Loss "
        f"recycling {recipe.BOLTZ2_LOSS['recycling_steps']} / sampling {recipe.BOLTZ2_LOSS['sampling_steps']} / "
        f"deterministic, MPNN {recipe.MPNN_WEIGHTS} T={recipe.MPNN_TEMP})"
    ),
    "target": {
        k: TARGET[k]
        for k in (
            "name", "id", "pdb", "chain", "length", "seq_sha256", "copies", "use_msa", "source", "fasta",
            "fasta_sha256", "fasta_records", "fasta_record_used", "first_record", "msa", "msa_sha256", "tokens_target",
        )
    },
    "epitope": EPITOPE,  # None means the contact loss covers the whole target.
    "stages": STAGES,
    "binder_length": L,
    "host_class": host_class(),
    "identity_key_pre": identity_key(),
    "pid": os.getpid(),
}
results = {"manifest": manifest, "run": None, "status": "started"}


def dump():
    results["t_process_total_s"] = time.time() - T0
    json.dump(
        results, open(OUT / "results.json", "w"), indent=1, default=lambda o: float(o) if hasattr(o, "item") else str(o)
    )


dump()
try:
    t = time.time()
    import jax, jax.numpy as jnp, numpy as np, equinox as eqx
    import importlib.metadata as md
    from mosaic.common import TOKENS
    from mosaic.losses.structure_prediction import IPTMLoss

    STACK = recipe.import_stack()  # Import dependencies before taking the numeric-state snapshot.
    # Install optimizations before the snapshot, any tracing and the model load.
    if args.levers in ("fast", "big"):
        from mosaic_opt import changes, levers

        for change in changes.changed_code():
            levers.give_way(*change, args.levers)
    LEVERS = recipe.install_levers(args.levers)
    # `levers_off` lists optimizations disabled by MODEL_OPT_LEVERS_OFF or by a change to joltz.
    manifest["levers_at_install"] = recipe.levers_record()
    manifest["levers"] = dict(manifest["levers_at_install"])
    manifest["levers_label"] = LEVERS["label"] if LEVERS else None
    manifest["levers_off"] = list(LEVERS.get("levers_off") or []) if LEVERS else []
    # Load fastload and numstate from mosaic.fast, or from mosaic_fast/ if absent.
    fastload, numstate, KIT_MODULES = recipe.kit_modules()
    print(f"[run] kit_modules source={KIT_MODULES['source']} files={KIT_MODULES['files']}", flush=True)
    manifest["kit_modules"] = KIT_MODULES
    manifest["t_import_s"] = time.time() - t
    manifest["versions"] = {
        "jax": jax.__version__,
        "jaxlib": md.version("jaxlib"),
        "jax-cuda12-plugin": (
            md.version("jax-cuda12-plugin")
            if any(d.metadata["Name"].lower() == "jax-cuda12-plugin" for d in md.distributions())
            else "n/a"
        ),
        "equinox": eqx.__version__,
        "torch": md.version("torch"),
        "numpy": np.__version__,
        "mosaic": md.version("mosaic")
        if any(d.metadata["Name"].lower() == "mosaic" for d in md.distributions())
        else "source",
    }
    for dist in ("mosaic", "joltz", "boltz"):
        try:
            txt = md.distribution(dist).read_text("direct_url.json")
            if txt:
                manifest["versions"][dist + "_direct_url"] = json.loads(txt)
        except Exception:
            pass
    manifest["jax_devices"] = [str(d) for d in jax.devices()]
    manifest["jax_backend"] = jax.default_backend()
    assert jax.default_backend() == "gpu", (
        f"JAX is not using the GPU (backend={jax.default_backend()}). Check that jax, jaxlib and "
        "jax-cuda12-plugin have the same version."
    )
    NS0 = numstate.snapshot()
    manifest["numeric_state_S0"] = NS0
    manifest["precision_statement"] = {
        "jax_default_matmul_precision": str(jax.config.jax_default_matmul_precision),
        "jax_enable_x64": bool(jax.config.jax_enable_x64),
        "dtype": "float32 params/activations (stock)",
        "xla_gpu_deterministic_ops": "--xla_gpu_deterministic_ops=true" in os.environ.get("XLA_FLAGS", ""),
        "joltz_deterministic": True,
    }
    t = time.time()
    model, manifest["load_path"] = recipe.load_model(args.weights)
    manifest["t_load_boltz2_s"] = time.time() - t
    if args.levers:
        from mosaic_opt.changes import any_change

        if any_change():
            print(
                "[mosaic-opt] WARNING: joltz or jax.nn has been changed, which this mode might ignore. To be sure "
                "that your change is used, give --mode exact.",
                flush=True,
            )
    manifest["param_fingerprint"] = fastload.fingerprint(model)
    ck = Path(os.environ.get("MOSAIC_CACHE_DIR", "~/.cache/mosaic")).expanduser() / "boltz" / "boltz2_conf.ckpt"
    manifest["boltz2_ckpt_sha256"] = sha256_file(ck) if ck.exists() else "n/a"
    t = time.time()
    mpnn = recipe.load_mpnn()
    manifest["t_load_mpnn_s"] = time.time() - t
    try:
        import mosaic.proteinmpnn as _pm

        manifest["mpnn_weight_sha256"] = {
            f.name: sha256_file(f) for f in (Path(_pm.__file__).parent / "weights").glob("*.pt")
        }
    except Exception as e:
        manifest["mpnn_weight_sha256"] = f"n/a {e}"
    # Featurize the target, or load frozen features from an earlier run.
    t = time.time()
    if args.features_in:
        features, got = recipe.load_frozen_features(args.features_in, args.features_sha)
        manifest["features"] = {"source": f"frozen npz {args.features_in}", "sha256": got}
    else:
        features, _writer = recipe.featurize(model, L, TARGET)
        features = recipe.as_jax(features)
        manifest["features"] = {
            "source": (
                f"in-process boltz featurization of {recipe.target_words(TARGET)} "
                f"({recipe.msa_words(TARGET)}; no server)"
            )
        }
        if args.features_out:
            fo, manifest["features"]["sha256"] = recipe.save_features(args.features_out, features)
            manifest["features"]["frozen_out"] = fo
    manifest["features"]["ref_pos_sha16"] = sha16(features["ref_pos"])
    manifest["features"]["n_keys"] = len(features)
    manifest["features"]["msa_rows"] = int(features["msa"].shape[1])
    manifest["t_features_s"] = time.time() - t
    n_tok = int(features["res_type"].shape[1])
    manifest["n_tokens"] = n_tok
    manifest["n_atoms_padded"] = int(features["atom_pad_mask"].shape[-1])
    assert n_tok == recipe.tokens(TARGET, L), (
        f"the input has {n_tok} tokens, but expected {recipe.tokens(TARGET, L)} (target "
        "length x copies + binder length)"
    )
    loss = recipe.build_loss(model, mpnn, dict(features), epitope_idx=EPITOPE["idx"] if EPITOPE else None)
    dump()
    seed = args.seed
    rec = {"seed": seed}
    x0 = recipe.x0(seed, L)
    rec["x0_sha16"] = sha16(x0)
    # Stage 2 starts from stage 1's best PSSM.
    (s1, s2) = recipe.design(loss, x0, seed, STAGES, trajectory_fn=recipe.trajectory_record)
    x1, best1, tr1, x2, best2, tr2 = s1["x"], s1["best"], s1["trajectory"], s2["x"], s2["best"], s2["trajectory"]
    rec["t_stage1_s"] = s1["wall_s"]
    rec["t_stage2_s"] = s2["wall_s"]
    times = [r["time"] for r in tr1 + tr2]
    rec.update(
        {
            "t_design_opt_s": rec["t_stage1_s"] + rec["t_stage2_s"],
            "t_first_iter_s": times[0],
            "t_iter_stage1_steady_s": float(np.mean(times[2 : args.steps1])),
            "t_iter_stage2_first_s": times[args.steps1],
            "t_iter_stage2_steady_s": float(np.mean(times[args.steps1 + 2 :])),
            "loss_traj": [r["loss"] for r in tr1 + tr2],
            "nnz_last": tr2[-1]["nnz"],
        }
    )
    X1, B1, X2, B2 = (np.asarray(a) for a in (x1, best1, x2, best2))
    for nm, arr in [("x1", X1), ("best1", B1), ("x2", X2), ("best2", B2)]:
        rec[f"{nm}_sha16"] = sha16(arr)
    rec["seq_stage2_x"] = "".join(TOKENS[i] for i in X2.argmax(-1))
    rec["seq_stage2_best"] = "".join(TOKENS[i] for i in B2.argmax(-1))
    rec["loss_traj_sha256"] = hashlib.sha256(np.asarray(rec["loss_traj"], dtype=np.float64).tobytes()).hexdigest()
    np.savez(
        OUT / f"pssm_seed{seed}.npz",
        x0=np.asarray(x0),
        x1=X1,
        best1=B1,
        x2=X2,
        best2=B2,
        loss_traj=np.array(rec["loss_traj"]),
    )
    t = time.time()
    o = recipe.refold(model, X2, features)
    jax.block_until_ready(o.pae)
    rec["t_refold_s"] = time.time() - t
    rec["refold_iptm"] = float(-IPTMLoss()(jnp.asarray(X2), o, key=jax.random.key(recipe.REFOLD_KEY))[0])
    rec["refold_plddt_binder_mean"] = float(np.asarray(o.plddt)[:L].mean())
    rec["refold_pae_bt_mean"] = float(np.asarray(o.pae)[:L, L:].mean())
    coords = np.asarray(o.structure_coordinates)
    rec["refold_coords_sha16"] = sha16(coords)
    rec["refold_pae_sha16"] = sha16(o.pae)
    rec["refold_plddt_sha16"] = sha16(o.plddt)
    np.savez(OUT / f"refold_seed{seed}.npz", pae=np.asarray(o.pae), plddt=np.asarray(o.plddt), coords=coords)
    rec["numeric_state_unchanged"] = numstate.diff(NS0, numstate.snapshot()) == {}
    results["run"] = rec  # Save results before the checks below, which can raise.
    recipe.require_finite(rec["loss_traj"], coords, o.pae, o.plddt)
    # Run the optimizations' final checks and record their status.
    manifest["levers"] = recipe.levers_finalize(args.tag)
    manifest["peak"] = recipe.peak_memory()
    print(recipe.peak_line(args.tag, manifest["peak"]), flush=True)
    results["manifest"]["identity_key_post"] = identity_key()
    results["status"] = "ok"
    print(
        f"[run] {args.tag}: tokens {n_tok} load {manifest['t_load_boltz2_s']:.1f}s feat "
        f"{manifest['t_features_s']:.1f}s first_step {rec['t_first_iter_s']:.1f}s steady "
        f"{rec['t_iter_stage1_steady_s']:.3f}s/step opt {rec['t_design_opt_s']:.1f}s refold "
        f"{rec.get('t_refold_s', float('nan')):.1f}s loss[0]={rec['loss_traj'][0]!r} "
        f"loss[-1]={rec['loss_traj'][-1]!r} best2={rec['best2_sha16']} iptm={rec.get('refold_iptm')} "
        f"seq={rec['seq_stage2_x']}",
        flush=True,
    )
except Exception:
    results["status"] = "error"
    results["error"] = traceback.format_exc()
    print(results["error"], flush=True)
finally:
    dump()
    print(f"[run] {args.tag} done in {time.time() - T0:.0f}s status={results['status']}", flush=True)
sys.exit(0 if results["status"] == "ok" else 1)
