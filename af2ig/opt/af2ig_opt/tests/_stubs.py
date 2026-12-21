"""Test stubs that let the package tests run without jax, TensorFlow or weights."""

from __future__ import annotations

import importlib.metadata as md
import json
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))  # af2ig/
KIT = os.path.join(TREE, "opt", "forward", "af2ig_kit")

STUB_DRIVER = r'''import argparse, glob, json, os, sys, time
p = argparse.ArgumentParser()
for f in ("-pdbdir", "-outpdbdir", "-scorefilename", "-checkpoint_name", "-af2_dir", "-timers", "-runlist"): p.add_argument(f, type=str, default="")
p.add_argument("-precompile", type=int, default=0); p.add_argument("-recycle", type=int, default=3); p.add_argument("-seed", type=int, default=0)
p.add_argument("-program_cache", type=str, default=""); p.add_argument("-prefetch", type=int, default=0); p.add_argument("-overlap_output", type=int, default=0)
p.add_argument("-trimul_chunk", type=str, default=""); p.add_argument("-subbatch", type=int, default=0); p.add_argument("-tmpl_pointwise_sub", type=int, default=0)
for f in ("-fast", "-host_outputs", "-device_params", "-sort_by_length", "-flash_attn", "-fused_triattn", "-fused_trimul", "-opm_reassoc"): p.add_argument(f, action="store_true")
a = p.parse_args()
if a.fast: a.device_params = a.host_outputs = a.sort_by_length = True
SKIP = os.environ.get("STUB_DRIVER_SKIP_TAG", "")  # The design with this tag fails.
if os.environ.get("STUB_DRIVER_NO_TIMERS") == "1": a.timers = ""
def emit(kind, **kw):
    if a.timers:
        kw.update(kind=kind, t=time.time(), pid=os.getpid())
        with open(a.timers, "a") as fh: fh.write(json.dumps(kw, default=str) + "\n")
emit("proc_start", argv=sys.argv, env={k: os.environ.get(k) for k in ("XLA_FLAGS", "XLA_PYTHON_CLIENT_MEM_FRACTION", "CUDA_VISIBLE_DEVICES")}, jax="stub", seed=a.seed,
     devices=["cuda:0"])
TRIMUL = tuple(int(x) for x in a.trimul_chunk.split(":")) if a.trimul_chunk else None
SUBB = set()
PS = {"eng": 0, "dis": 0}
def pairstack_census(final=False):
    return {"installed": True,
            "trimul_chunk": None if TRIMUL is None else {"rows": TRIMUL[0], "min_residues": TRIMUL[1], "engaged_traces": PS["eng"], "disengaged_traces": PS["dis"], "shapes": {}, "producer": "opt_core.mem.rowpair_jax.rowchunk"}}
print("Found GPU and will use it to run AF2")
files = sorted(glob.glob(os.path.join(a.pdbdir, "*.pdb")))
emit("runner_ready", dt=0.01, n_inputs=len(files))
emit("params_loaded", dt=0.01, params_dir=a.af2_dir)
if a.device_params: emit("params_on_device", dt=0.01)
def length(f):
    return sum(1 for l in open(f) if l.startswith("ATOM") and l[12:16].strip() == "CA")
def compiled(L):
    return L                                                    # one program per distinct length (the real driver's rule)
PROGS = set()
if a.precompile:
    shapes = sorted({compiled(length(f)) for f in files})
    for L in sorted(shapes):
        src = "loaded" if (a.program_cache and os.environ.get("STUB_PROGRAM_LOADED") == "1") else "traced"
        emit("precompile_shape", L_compiled=L, dt=0.05, source=src)
        emit("program", tag=None, L_compiled=L, source=src, key="stubkey", **({"t_load": 0.05, "bytes": 123} if src == "loaded" else {"t_trace": 0.02, "t_lower": 0.01, "t_compile": 0.02, **({"t_store": 0.01, "bytes": 123} if a.program_cache else {})}))
        PROGS.add(L)
    emit("precompile_done", n_shapes=len(shapes), threads=a.precompile, dt=0.1); print("precompile: done in 0.1 s")
os.makedirs(a.outpdbdir, exist_ok=True)
hdr = ["binder_aligned_rmsd", "pae_binder", "pae_interaction", "pae_target", "plddt_binder", "plddt_target", "plddt_total", "target_aligned_rmsd", "time"]
with open(a.scorefilename, "a") as sc:
    sc.write("SCORE:     " + " ".join(hdr) + " description\n")
    for f in files:
        tag = os.path.basename(f)[:-4] + "_af2pred"
        if SKIP and tag[:-8] == SKIP:
            emit("failed", tag=f, err=os.environ.get("STUB_DRIVER_ERROR", "Exception('stub: skipped')")); print("Struct with tag %s failed" % f); continue
        with open(os.path.join(a.outpdbdir, tag + ".pdb"), "w") as fh: fh.write("ATOM      1  N   MET A   1       0.000   0.000   0.000  1.00 90.00           N\n")
        sc.write("SCORE:     " + " ".join("%8.3f" % (1.0 + i) for i in range(8)) + " %8.3f        %s\n" % (0.5, tag))
        with open(a.checkpoint_name, "a") as fh: fh.write(tag[:-8] + "\n")
        L = length(f)
        if TRIMUL is not None:
            PS["eng" if L >= TRIMUL[1] else "dis"] += 2  # The stub counts two TriangleMultiplication traces per design.
            emit("pairstack", L_compiled=L, **pairstack_census())
        if a.tmpl_pointwise_sub and not SUBB and L not in SUBB:
            emit("tmpl_pointwise_sub", value=a.tmpl_pointwise_sub, stock_value=128)
        if a.subbatch and L not in SUBB:
            SUBB.add(L); emit("subbatch", L_compiled=L, value=a.subbatch, source="requested", tokens=L, stock_value=4, estimated_bytes=None, device_bytes=None, requested=a.subbatch, details={}, policy="opt_core.jax_design.subbatch_policy")
        if (a.precompile or a.program_cache) and L not in PROGS:
            PROGS.add(L); emit("program", tag=tag[:-8], L_compiled=L, source="traced", key="stubkey", t_trace=0.02, t_lower=0.01, t_compile=0.02, **({"t_store": 0.01, "bytes": 123} if a.program_cache else {}))
        emit("design", tag=tag[:-8], L=L, L_compiled=L, t_model=1.5, t_output=0.1, t_total=1.7,
             **({} if os.environ.get("STUB_DRIVER_NO_PEAK") == "1" else {"peak_bytes_in_use": 5000000000}))
        print("Tag: %s reported success in 1.7 seconds" % tag)
if a.flash_attn:
    served = int(os.environ.get("STUB_FLASH_SERVED", "12")); aunexp = os.environ.get("STUB_FLASH_UNEXPECTED", "")
    fb = ({"no_pair_bias": 4} if served else {"below_size_rule": 16}) | ({aunexp: 1} if aunexp else {})
    emit("flash_attn", L_compiled=None, final=True, name="F1.pallas_attn", impl="pallas_attn", origin="core", state="on" if served else "skipped", served=served, calls=served + sum(fb.values()), errors={},
         fallback=sum(fb.values()), fallback_by=fb, min_tokens=0, shapes={}, partial=not served, gate_source="default", all_calls=False, precision="tf32")
if a.fused_triattn:
    fserved = int(os.environ.get("STUB_FUSED_SERVED", "4")); unexp = os.environ.get("STUB_FUSED_UNEXPECTED", "")
    emit("fused_triattn", L_compiled=None, final=True, name="F1.fpf_pallas_triattn", impl="fpf_pallas_f32", origin="core", state="on" if fserved else "skipped", served=fserved, bridge=("on:stubrow@min_len0/0" + ("+core_bfloat16" if os.environ.get("AF2IG_OPT_TRIATTN_CORE_DTYPE") == "bf16" else "")), providers=({"triattn_xla:stubrow": fserved} if fserved else {}),
      calls=fserved + (1 if unexp else 0) + (0 if fserved else 4), errors={},
         fallback=(1 if unexp else 0) + (0 if fserved else 4), fallback_by=({unexp: 1} if unexp else {}) | ({} if fserved else {"dtype_not_served": 4}), shapes={"N100xC128xH4": fserved} if fserved else {}, partial=not fserved, first=None, precision="tf32", key_mask="by_line", cc="9.0", tiles="own:9.0", jax="0.5.3")
if a.fused_trimul:
    mserved = int(os.environ.get("STUB_FTRIMUL_SERVED", "4")); mfallback = int(os.environ.get("STUB_FTRIMUL_FALLBACK", "0" if mserved else "4"))
    emit("fused_trimul", L_compiled=None, final=True, name="F2.fpf_pallas_trimul", impl="fpf_pallas_f32", origin="core", state="on" if mserved else "skipped", served=mserved, calls=mserved + mfallback, errors={},
         fallback=mfallback, fallback_by={"dtype_not_bf16": mfallback} if mfallback else {}, shapes={"N100xC128": mserved} if mserved else {}, partial=bool(mfallback) and not mserved, first=None, precision="tf32", cc="9.0", tiles="own:9.0", jax="0.5.3")
if a.opm_reassoc:
    oserved = int(os.environ.get("STUB_OPM_SERVED", "2"))
    emit("opm_reassoc", L_compiled=None, final=True, name="LOCAL.af2ig.opm_reassoc", impl="opm_reassoc_jax", origin="kit", state="on" if oserved else "skipped", served=oserved, calls=oserved, errors={},
         fallback=0, fallback_by={}, shapes={"S5xN100xM256": oserved} if oserved else {}, partial=False, first=None, precision="default", backend="gpu", jax="0.5.3", lever="L12")
if TRIMUL is not None:
    emit("pairstack", L_compiled=None, final=True, **pairstack_census(final=True))
if a.program_cache:
    os.makedirs(a.program_cache, exist_ok=True)
    nl = len(PROGS) if os.environ.get("STUB_PROGRAM_LOADED") == "1" else 0
    emit("program_store", loaded=nl, traced=len(PROGS) - nl, stored=len(PROGS) - nl, load_failed=0, store_failed=0, events=[], bytes_loaded=123 * nl, bytes_stored=123 * (len(PROGS) - nl), entries=len(PROGS), dir=a.program_cache, static_key="stubkey")
    print(f"[af2ig-opt] LEVER name=L13 state=on impl=serialize_executable origin=kit flag=-program_cache dir={a.program_cache} loaded={nl} traced={len(PROGS) - nl}", file=sys.stderr)
if a.prefetch:
    emit("prefetch", impl="thread_lookahead", depth=a.prefetch, workers=1, queued=len(files), taken=len(files), ready=max(0, len(files) - 1), waited=min(1, len(files)), skipped=0, unscheduled=0, errors=0, wait_s=0.2, work_s=0.5 * len(files), overlap_s=max(0.0, 0.5 * len(files) - 0.2), state="on")
    print(f"[af2ig-opt] LEVER name=L15 state=on impl=thread_lookahead origin=kit flag=-prefetch depth={a.prefetch} queued={len(files)} taken={len(files)}", file=sys.stderr)
if a.overlap_output:
    emit("output_writer", impl="thread_writer", depth=a.overlap_output, jobs=len(files), errors=0, busy_s=0.3 * len(files), lag_s=0.1, blocked_s=0.0, max_pending=1, state="on")
    print(f"[af2ig-opt] LEVER name=L16 state=on impl=thread_writer origin=kit flag=-overlap_output depth={a.overlap_output} jobs={len(files)}", file=sys.stderr)
emit("proc_end", n_done=len(files))
'''


from opt_core.gates import sha256_file as sha256  # noqa: E402


def make_tree(tmp, pins_ok=True, pins_absent=False):
    """Build a stub af2ig tree under `tmp` and return (tree, env)."""
    tree = os.path.join(tmp, "af2ig")
    os.makedirs(os.path.join(tree, "stock"))
    os.makedirs(os.path.join(tree, "opt"))
    shutil.copyfile(os.path.join(TREE, "stock", "check_pins.py"), os.path.join(tree, "stock", "check_pins.py"))
    shutil.copyfile(os.path.join(TREE, "opt", "pyproject.toml"), os.path.join(tree, "opt", "pyproject.toml"))
    real = json.load(open(os.path.join(TREE, "stock", "PINS.json"), encoding="utf-8"))
    ck = os.path.join(tmp, "checkout", "af2_initial_guess")
    os.makedirs(ck)
    with open(os.path.join(ck, "predict_pdb.py"), "w") as fh:
        fh.write(STUB_DRIVER)
    params = os.path.join(tmp, "params")
    os.makedirs(os.path.join(params, "params"))
    wp = os.path.join(params, "params", "params_model_1_ptm.npz")
    with open(wp, "wb") as fh:
        fh.write(b"stub weights")
    have = md.version("pip") if _installed("pip") else md.version("setuptools")
    name = "pip" if _installed("pip") else "setuptools"
    pins = dict(real)
    pins["pins"] = {name: have if pins_ok else "0.0.1"}
    if pins_absent:
        pins["pins"]["af2ig-no-such-distribution"] = "1.0"
    pins["pins_gpu_only"] = []
    pins["checkout"] = dict(
        real["checkout"], relpaths=["af2_initial_guess/predict_pdb.py"], patched_relpaths=[], n_files=1
    )
    pins["weights"] = dict(real["weights"], sha256=sha256(wp), bytes=os.path.getsize(wp))
    with open(os.path.join(tree, "stock", "PINS.json"), "w", encoding="utf-8") as fh:
        json.dump(pins, fh, indent=1)
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(
            (
                "AF2IG_OPT", "AF2_SUBBATCH", "JAX_COMPILATION", "JAX_PERSISTENT", "CUDA_MPS_", "MODEL_OPT_JIT_ROOT",
                "MODEL_OPT_LEVERS_OFF", "XLA_FLAGS",
            )
        )
    }
    env.update(
        {
            "AF2IG_OPT_HOME": tree,
            "AF2IG_OPT_KIT": KIT,
            "AF2IG_DIR": ck,
            "AF2_PARAMS": params,
            "AF2IG_OPT_CACHE_DIR": os.path.join(tmp, "cache"),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    env.pop("MODEL_OPT_TARGET_GPU", None)
    env = prepend_pythonpath(env, OPT)  # Put the package on PYTHONPATH for subprocesses.
    return tree, env


def _installed(name):
    try:
        md.version(name)
        return True
    except md.PackageNotFoundError:
        return False


def inputs(tmp, n=2):
    d = os.path.join(tmp, "in")
    os.makedirs(d, exist_ok=True)
    src = os.path.join(KIT, "tests", "inputs", "pdbs")
    names = sorted(os.listdir(src))[:n]
    for nm in names:
        shutil.copyfile(os.path.join(src, nm), os.path.join(d, nm))
    return d, [nm[:-4] for nm in names]


def long_input(in_dir, name, n_res):
    os.makedirs(in_dir, exist_ok=True)
    with open(os.path.join(in_dir, name + ".pdb"), "w") as fh:
        for i in range(n_res):
            chain = "A" if i < n_res // 2 else "B"
            fh.write(
                "ATOM  %5d  CA  GLY %s%4d    %8.3f%8.3f%8.3f  1.00 90.00           C\n"
                % (i + 1, chain, i % 9999 + 1, 3.8 * i, 0.0, 0.0)
            )
    return name


OPT = os.path.join(TREE, "opt")


def _stub_module(path_no_ext, mod):
    if path_no_ext.endswith(".py"):
        os.makedirs(os.path.dirname(path_no_ext), exist_ok=True)
        stub = path_no_ext
    else:
        os.makedirs(path_no_ext, exist_ok=True)
        stub = os.path.join(path_no_ext, "__init__.py")
    with open(stub, "w", encoding="utf-8") as fh:
        fh.write(f'raise ImportError("{mod} absent from this core (shadowed by the test)", name="{mod}")\n')


def shadow_core(tmp, name, *, version=None, strip_version=False, drop=()):
    """Copy the installed opt_core into tmp/<name> and return that directory for PYTHONPATH."""
    import re, opt_core

    pkg = os.path.dirname(opt_core.__file__)
    d = os.path.join(tmp, name)
    shutil.copytree(pkg, os.path.join(d, "opt_core"), ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    ini = os.path.join(d, "opt_core", "__init__.py")
    if strip_version:
        t = open(ini, encoding="utf-8").read()
        open(ini, "w", encoding="utf-8").write(
            re.sub(r'^__version__\s*=\s*[\'"][^\'"]+[\'"]\s*\n', "", t, count=1, flags=re.M)
        )
    elif version:
        t = open(ini, encoding="utf-8").read()
        open(ini, "w", encoding="utf-8").write(
            re.sub(r'__version__\s*=\s*[\'"][^\'"]+[\'"]', f'__version__ = "{version}"', t, count=1)
        )
    for rel in drop:
        q = os.path.join(d, "opt_core", rel)
        shutil.rmtree(q) if os.path.isdir(q) else (os.remove(q) if os.path.exists(q) else None)
        _stub_module(q, "opt_core." + rel.replace(".py", "").replace("/", "."))
    return d


def prepend_pythonpath(env, *dirs):
    e = dict(env)
    parts = list(dirs) + ([e["PYTHONPATH"]] if e.get("PYTHONPATH") else [])
    e["PYTHONPATH"] = os.pathsep.join(parts)
    return e


def run_cli(args, env, cwd=None, no_site=False):
    """Run `python -m af2ig_opt`, under `python -S` if `no_site`."""
    import subprocess

    if no_site:
        env = prepend_pythonpath(env, OPT)
    r = subprocess.run(
        [sys.executable] + (["-S"] if no_site else []) + ["-m", "af2ig_opt"] + list(args),
        env=env,
        capture_output=True,
        text=True,
        cwd=cwd or os.path.dirname(HERE),
    )
    norm = lambda t: re.sub(r'(-program_cache(?:", "| ))([^" \n]*/programs)', lambda m: m.group(1) + "<programs>", t)
    return r.returncode, norm(r.stdout), norm(r.stderr)


def records(stdout: str):
    """Parse the driver's JSON timer records relayed to stdout."""
    return [json.loads(l) for l in stdout.splitlines() if l.startswith("{")]


def run_files(out_dir: str):
    return sorted(os.listdir(out_dir))
