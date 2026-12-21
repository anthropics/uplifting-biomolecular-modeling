"""Run AtlasFold with inference optimizations.

Commands:
  pred [options] -- monomer|multimer --input-fasta FILE --out-dir DIR
                           Predict structures. Everything after -- goes to 'atlasfold'.
  check                    Check the installation and GPU without running the model.
  warm [--multimer]        Compile the GPU kernels of a mode ahead of time.
  install [--weights DIR]  Report weight files that are missing or differ from the expected ones.
                           To install the kit, run 'bash run.sh install'.

The default mode is off (the original code), unless ATLASFOLD_OPT is set.
The atlasfold options --model-path and --lm-path default to the files in the weights directory.
"""

import argparse
import os
import sys
import time

from . import TAG, ENV, __version__, inputs_hint
from .modes import MODE_NAMES

P = f"[{TAG}]"


def _err(s):
    sys.stderr.write(s + "\n")
    sys.stderr.flush()


def _split(argv):
    if "--" in argv:
        i = argv.index("--")
        return argv[:i], argv[i + 1 :]
    return argv, []


def _inject_weights(stock, weights_root):
    """Add --model-path and --lm-path from the weights root unless given."""
    from . import weights as W

    notes = []
    if not stock or stock[0] not in ("monomer", "multimer"):
        return stock, notes
    root = W.weights_dir(weights_root)
    # Prefer --cache-dir if the default weights root is missing.
    unnamed = not weights_root and root == "/weights/atlasfold" and not os.path.isdir(root)
    if not root or (unnamed and inputs_hint.paths(stock).cache_dir):
        return stock, notes
    p = W.paths(root)
    out, given = list(stock), inputs_hint.paths(stock)
    if given.model_path is None:
        out += ["--model-path", p["monomer" if stock[0] == "monomer" else "multimer"]]
        notes.append("model-path<-weights_dir")
    if given.lm_path is None:
        out += ["--lm-path", p["lm"]]
        notes.append("lm-path<-weights_dir")
    try:
        from opt_core.weights_folder import warn_of_failed
    except ImportError:  # Mode off doesn't need opt_core, and the other modes check its version later.
        return out, notes
    warn_of_failed(P, [path for path in p.values() if path in out])
    return out, notes


def _expected_outputs(stock):
    given = inputs_hint.paths(stock)
    records = inputs_hint.read_records(given.input_fasta) if os.path.isfile(given.input_fasta or "") else []
    return [os.path.join(given.out_dir or "", r["name"], "done.txt") for r in records], given.out_dir


JIT_ROOT_ENV = "MODEL_OPT_JIT_ROOT"
JIT_KEY_ENV = "MODEL_OPT_STACK_KEY"


def jit_env(environ=None):
    """Set JIT cache directories under $MODEL_OPT_JIT_ROOT, keyed by library versions and GPU."""
    env = os.environ if environ is None else environ
    root = (env.get(JIT_ROOT_ENV) or "").strip()
    if not root:
        return None
    try:
        from opt_core import jit_cache as J

        key = (env.get(JIT_KEY_ENV) or "").strip() or J.key_facts()["key"]
        fields = [f"jit_root={root}", f"cache_key={key}"]
        for var, (val, how) in sorted(J.cache_env(root, key, environ=env).items()):
            if how == "keyed":
                try:
                    os.makedirs(val, exist_ok=True)
                except OSError as e:
                    fields.append(f"{var}=unwritable:{type(e).__name__}")
                    continue
            env[var] = val
            fields.append(f"{var}={how}")
        env.setdefault(JIT_KEY_ENV, key)
        return " ".join(fields)
    except Exception as e:  # noqa: BLE001
        return f"jit_root={root} cache_key=unresolved:{type(e).__name__}"


def cmd_pred(a, stock, needs_gpu=False):
    if not stock:
        _err(
            f"{P} usage: atlasfold-opt pred --mode M -- monomer|multimer --input-fasta X --out-dir Y [atlasfold flags]"
        )
        return 2
    note = jit_env()  # Set before anything compiles, since Triton reads TRITON_CACHE_DIR at first compile.
    if note:
        if "unresolved:" in note or "unwritable:" in note or os.environ.get("MODEL_OPT_VERBOSE") == "1":
            _err(f"{P} NOTE {note}")
    stock, notes = _inject_weights(stock, a.weights)
    expected, out_dir = _expected_outputs(stock)
    t0 = time.time()
    if a.mode == "off":
        from . import stock_pred, det as D

        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            _err(
                f"{P} EXECUTION mode=off route=subprocess(clean env) det={a.det} argv={' '.join(stock)} "
                f"injected={','.join(notes) or 'none'}"
            )
        else:
            _err(f"{P} Running with --mode off.")
        rc = stock_pred.run(stock, extra_env=D.env_for_subprocess(a.det))
    else:
        from . import enable

        enable(
            a.mode,
            strict=needs_gpu,
            det=a.det,
            n_gpu=a.n_gpu,
            allow_partial=a.allow_partial,
            trigger="cli",
            inputs=inputs_hint.from_argv(stock),
        )
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            _err(
                f"{P} EXECUTION mode={a.mode} route=in-process det={a.det} argv={' '.join(stock)} "
                f"injected={','.join(notes) or 'none'}"
            )
        from . import phase_timing, workers

        phase_timing.install()
        # --gpu-ids workers are new interpreters, so each enables the mode itself.
        w = workers.install(a.mode, a.det, a.allow_partial)
        ids = workers.gpu_ids_of(stock)
        if ids:
            _err(
                f"{P} WORKERS gpu_ids={','.join(ids)} "
                f"activation={'per-worker' if w['installed'] else 'unavailable:' + str(w['reason'])} "
                f"mode={a.mode} det={a.det}"
            )
        from atlasfold.cli import main as stock_main
        from .hooks import LeverAborted

        old = sys.argv
        try:
            sys.argv = ["atlasfold", *stock]
            rc = stock_main(list(stock))
            rc = int(rc or 0)
        except SystemExit as x:
            rc = x.code if isinstance(x.code, int) else 1
        except LeverAborted as x:
            rc = 1
            _err(f"{P} ERROR: optimization {x.lever} stopped the run: {x.reason} ({x.hint})")
        except Exception as x:  # noqa: BLE001
            rc = 1
            _err(f"{P} RUN failed with {type(x).__name__}: {str(x)[:400]}")
            if "Failed to find C compiler" in str(x):
                _err(f"{P} To run without a C compiler, add --kernel torch to the options after --.")
        finally:
            sys.argv = old
    n_done, n_expected = sum(map(os.path.exists, expected)), len(expected)
    complete = n_done == n_expected
    if not complete or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _err(
            f"{P} OUTPUTS {'complete' if complete else 'incomplete'} files={n_done} "
            f"expected={n_expected} out_dir={out_dir}"
        )
    gates_ok, refused = True, []
    if a.mode != "off":
        from .stack import doubtful, gates_verdict, warn_of_losses

        refused = [*gates_verdict()["refused"], *workers.refused()]
        gates_ok = not refused
    code = 0
    if rc != 0 or not complete:
        code = 2 if rc == 2 else 1
    if not gates_ok and (code or any(doubtful(why) for _, why in refused)):
        code = 3
    elif a.mode != "off" and not code:
        from opt_core import lost

        lost.repeat()
        warn_of_losses(refused)
    if code or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _err(
            f"{P} FINAL mode={a.mode} rc={rc} exit={code} outputs={n_done}/{n_expected} "
            f"gates={'ok' if gates_ok else 'refused:' + ';'.join(f'{l}:{r}' for l, r in refused)} "
            f"wall_s={time.time() - t0:.1f}"
        )
    elif out_dir:
        _err(f"{P} Results are in {out_dir}")
    return code


def _accepts_argv(fn):
    try:
        import inspect

        ps = list(inspect.signature(fn).parameters.values())
        return (
            bool(ps)
            and ps[0].default is not inspect.Parameter.empty
            or (bool(ps) and ps[0].kind == inspect.Parameter.VAR_POSITIONAL)
            or (bool(ps) and ps[0].default is None)
        )
    except Exception:  # noqa: BLE001
        return False


def kernel_probe(
    names=("flash_triattn", "fpf_triatt_pro", "fpf_triatt_epi", "fpf_triatt_k2b", "fpf_transition"),
):
    """Redirect each kernel's import to the bundled copy and check that it resolves."""
    rows = []
    try:
        from opt_core import kernels as Kr
    except Exception as e:  # noqa: BLE001
        return [{"kernel": "*", "ok": None, "reason": f"opt_core.kernels unavailable: {type(e).__name__}: {e}"}]
    for name in names:
        try:
            if name not in Kr.names():
                rows.append({"kernel": name, "ok": None, "reason": "not included in this opt_core version"})
                continue
            Kr.route(name)
            g = Kr.route_check(name)
            get = lambda k: g.get(k) if isinstance(g, dict) else getattr(g, k, None)
            det = get("details") or {}
            rows.append(
                {
                    "kernel": name,
                    "ok": bool(get("ok")),
                    "routed": det.get("routed"),
                    "resolved": det.get("resolved"),
                    "reason": get("reason"),
                }
            )
        except Exception as e:  # noqa: BLE001
            rows.append({"kernel": name, "ok": False, "reason": f"{type(e).__name__}: {e}"})
    return rows


def cmd_check(a, stock):
    from . import _core

    core = _core.gate()
    from .stack import _gpu_probe, _stock_facts
    from .modes import MODES, PLANNED
    from .registry import LEVERS
    from . import ablation as A

    gpu, st = _gpu_probe(), _stock_facts()
    ablated = A.requested()
    try:
        why = A.reasons(a.mode, ablated)
    except A.AblationError as e:
        _err(f"{P} NOT ACTIVE: reason=levers_off_refused: {e}")
        return 3
    ablated = list(why)
    abl = f" {A.TOKEN}={A.token(ablated)}" if ablated else ""
    cfg = os.path.basename(os.environ.get("ATLASFOLD_KIT_CONFIG", "")).removesuffix(".env") or "none"
    if (
        ablated
        or not st.get("importable")
        or not st.get("cuequivariance_torch")
        or os.environ.get("MODEL_OPT_VERBOSE") == "1"
    ):
        _err(
            f"{P} DRY-RUN mode={a.mode}{abl} config={cfg} kit={__version__} core={core['installed']['version']} "
            f"(pinned>={core['pinned']['version']} at {core['pinned']['path']}) "
            f"stock_importable={st.get('importable')} atlasfold_dist={st.get('dist_version')} "
            f"cueq={st.get('cuequivariance_torch')} gpu={gpu.get('name')} cc={gpu.get('cc')} torch={gpu.get('torch')}"
        )
    for lever in MODES.get(a.mode, []):
        d = LEVERS.get(lever, {})
        if lever in why:
            _err(
                f"{P} PLAN lever={lever} state=off reason={why[lever]} class={d.get('cls')} "
                f"strategy={d.get('strategy')}"
            )
            continue
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            _err(
                f"{P} PLAN lever={lever} class={d.get('cls')} strategy={d.get('strategy')} "
                f"site={d.get('site', '')[:110]}"
            )
    for lever in PLANNED.get(a.mode, []):
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            _err(f"{P} PLAN lever={lever} state=planned(not in {__version__})")
    from .hooks import atom_sdpa as _asd, denoiser_graph as _dg

    rows = kernel_probe() + [_asd.probe(), _dg.probe()]
    for row in rows:
        if (not row["ok"] and row.get("reason") != "no_cuda") or os.environ.get("MODEL_OPT_VERBOSE") == "1":
            _err(
                f"{P} KERNEL {row['kernel']} ok={row['ok']} routed={row.get('routed')} resolved={row.get('resolved')} "
                f"reason={row.get('reason')}"
            )
    if a.weights or os.environ.get("ATLASFOLD_WEIGHTS_DIR"):
        from . import weights as W

        root = W.weights_dir(a.weights)
        v = W.compare(root, quick=True)
        if not v["ok"] or os.environ.get("MODEL_OPT_VERBOSE") == "1":
            _err(
                f"{P} WEIGHTS {'present' if v['ok'] else 'MISSING'}: {v['checked']}/3 in {root} (sizes compared only, "
                "run install --weights to verify checksums)"
            )
    graph_row = next((r for r in rows if r["kernel"] == "cuda_graph"), None)
    # Fail if `denoiser_graph` is on and this GPU cannot capture CUDA graphs.
    if (
        "denoiser_graph" in MODES.get(a.mode, [])
        and "denoiser_graph" not in ablated
        and graph_row is not None
        and graph_row["ok"] is False
    ):
        _err(
            f"{P} CHECK ERROR: CUDA graph check failed ({graph_row['reason']}), and mode {a.mode} uses "
            "denoiser_graph. Set AFO_DENOISER_GRAPH_MAX_TOKENS=0 to run the denoiser without CUDA graphs."
        )
        return 3
    _err(f"{P} Check finished. GPU: {gpu.get('name') or 'none'}")
    return 0


def cmd_install(a, stock):
    from . import weights as W

    root = W.weights_dir(a.weights)
    if not root:
        _err(
            f"{P} install: pass --weights DIR or set ATLASFOLD_WEIGHTS_DIR (layout: "
            "DIR/atlaslm-3b-base/weights/atlaslm_3b_base.pth, DIR/atlasfold-260703/..., DIR/atlasfold-m-260725/...)"
        )
        return 2
    v = W.compare(root, quick=False)
    if v["ok"]:
        _err(f"{P} WEIGHTS present: {v['checked']}/3 in {root}, checksums match stock/PINS.json")
        return 0
    _err(f"{P} WEIGHTS NOTE: missing={v['missing']} differing={v['mismatched']} in {root} (for information only)")
    return 0


WARM_TOKENS_ENV = "AFO_WARM_TOKENS"
WARM_TOKENS_DEFAULT = 640  # Default warm-up length, large enough to compile the fused pair kernels.
_WARM_UNIT = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQ"


def warm_fasta_text(tokens=None) -> str:
    """Return a FASTA record of `tokens` residues (at least 16), defaulting to $AFO_WARM_TOKENS."""
    raw = os.environ.get(WARM_TOKENS_ENV, "")
    try:
        n = int(tokens if tokens is not None else (raw.strip() or WARM_TOKENS_DEFAULT))
    except ValueError:
        n = WARM_TOKENS_DEFAULT
    n = max(16, n)
    return ">warm\n" + (_WARM_UNIT * (n // len(_WARM_UNIT) + 1))[:n] + "\n"


def cmd_warm(a, stock):
    import tempfile

    d = tempfile.mkdtemp(prefix="afo_warm_")
    fa = os.path.join(d, "warm.fasta")
    with open(fa, "w") as f:
        f.write(warm_fasta_text())
    sub = "multimer" if a.multimer else "monomer"
    extra = ["--num-recycles", "1", "--num-samples", "1", "--num-steps", "2", "--seed", "1"]
    _err(f"{P} Warming up with a test input. Ignore its scores.")
    return cmd_pred(a, [sub, "--input-fasta", fa, "--out-dir", os.path.join(d, "out"), *extra], needs_gpu=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ours, stock = _split(argv)
    ap = argparse.ArgumentParser(
        prog="atlasfold-opt", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("verb", choices=("pred", "check", "warm", "install"))
    ap.add_argument("--mode", default=os.environ.get(ENV) or "off", choices=MODE_NAMES)
    ap.add_argument("--det", type=int, default=int(os.environ.get("AFO_DET", "0") or 0), choices=(0, 1))
    ap.add_argument("--n_gpu", type=int, default=1)
    ap.add_argument("--allow-partial", action="store_true", default=os.environ.get("AFO_ALLOW_PARTIAL") == "1")
    ap.add_argument(
        "--weights", default=None, help="Directory containing the model weights. Default: ATLASFOLD_WEIGHTS_DIR."
    )
    ap.add_argument(
        "--multimer", action="store_true", help="Use the multimer model for the warm command. Default: monomer."
    )
    a = ap.parse_args(ours)
    os.environ[ENV] = a.mode
    # The import hook in --gpu-ids workers reads these.
    os.environ.update(AFO_DET=str(a.det), AFO_ALLOW_PARTIAL=str(int(a.allow_partial)))
    # Keep the working directory off sys.path in child processes.
    if os.path.realpath(sys.argv[0]).endswith("-opt"):
        os.environ["PYTHONSAFEPATH"] = "1"
    return {"pred": cmd_pred, "check": cmd_check, "warm": cmd_warm, "install": cmd_install}[a.verb](a, stock)


if __name__ == "__main__":
    raise SystemExit(main())
