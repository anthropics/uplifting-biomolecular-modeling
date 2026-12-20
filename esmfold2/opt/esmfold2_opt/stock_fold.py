"""Run upstream ESMFold2 unmodified, for mode `off`.

Before importing torch, checks that no kit module, path entry, environment variable or import hook
is present. Results are staged for the launching process to write.

Usage:
    python -s -m esmfold2_opt.stock_fold --variant V --hf-repo REPO --input items.json --out_dir OUT --settings-json JSON
"""

import argparse
import contextlib
import functools
import json
import os
import sys
from typing import Optional
import time

from . import modes, report


PREFIX = "[esmfold2-opt stock]"
# Methods to call on the loaded model for each `--backend`.
BACKENDS = {"fused": [("set_kernel_backend", "fused"), ("set_chunk_size", None)], "shipped": []}
KIT_MODULE_PREFIXES = ("ef2_", "run_ef2_")
KIT_PATH_MARKER = "ef2_server.py"
DEFAULT_ENV_ABSENT = ("EF2_",)


def _forbidden(environ, spec) -> list:
    """Return names in `environ` that match `spec`, where entries ending in '_' are prefixes."""
    hits = []
    for s in spec:
        for k in environ:
            if k.startswith(s) if s.endswith("_") else k == s:
                hits.append(k)
    return sorted(set(hits))


def env_proof(env_absent, environ=None, modules=None, path=None) -> dict:
    """Check that no forbidden environment variable, module, path entry or import hook is present.

    Raises RuntimeError listing every violation.
    """
    environ = os.environ if environ is None else environ
    modules = sys.modules if modules is None else modules
    path = sys.path if path is None else path
    hits = _forbidden(environ, env_absent)
    kit_mods = sorted(m for m in modules if m.startswith(KIT_MODULE_PREFIXES))
    kit_dirs = sorted(p for p in path if p and os.path.isfile(os.path.join(p, KIT_PATH_MARKER)))
    armed = [type(f).__name__ for f in sys.meta_path if type(f).__module__ == "opt_core.autoload"]
    proof = {
        "env_absent": list(env_absent),
        "forbidden_present": hits,
        "kit_modules_loaded": kit_mods,
        "kit_dirs_on_path": kit_dirs,
        "autoload_armed": armed,
        "torch_loaded_before_proof": "torch" in modules,
        "isolated": bool(sys.flags.isolated),
        "no_user_site": bool(sys.flags.no_user_site),
        "ok": not (hits or kit_mods or kit_dirs or armed),
    }
    if not proof["ok"]:
        raise RuntimeError(
            f"{PREFIX} NOT STOCK: the environment is not clean. Forbidden variables: {hits}, kit modules loaded: "
            f"{kit_mods}, kit directories on sys.path: {kit_dirs}, import hooks: {armed}"
        )
    return proof


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        prog="python -s -m esmfold2_opt.stock_fold", description="Run ESMFold2 with the original code only."
    )
    ap.add_argument("--variant", required=True, choices=list(modes.VARIANTS))
    ap.add_argument(
        "--hf-repo",
        required=True,
        help="Hugging Face repository ID of the variant's checkpoint (stock/PINS.json, variants.<variant>.hf_repo).",
    )
    ap.add_argument("--input", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument(
        "--seeds",
        default=None,
        help=(
            "Comma-separated list of seeds. Overrides any 'seeds' key in an input. If no seeds are given anywhere, "
            "runs one unseeded prediction per input (seed=None)."
        ),
    )
    ap.add_argument(
        "--settings-json", required=True, help="Fold settings as JSON, in the form returned by Settings.as_dict()."
    )
    ap.add_argument(
        "--det",
        type=int,
        default=0,
        choices=(0, 1, 2),
        help="Determinism level. 1: use deterministic settings, 2: also set lm_encoder.lm_dropout=0.",
    )
    ap.add_argument(
        "--backend",
        default=None,
        choices=sorted(BACKENDS),
        help=(
            "Model calls to make after loading. fused: set_kernel_backend('fused') and set_chunk_size(None). shipped "
            "(default): no calls, the model as loaded by from_pretrained."
        ),
    )
    ap.add_argument(
        "--stage-dir",
        default=None,
        help="Directory for staged results, to be finished with outputs.finalise_staged. Default: <out_dir>/staged.",
    )
    ap.add_argument(
        "--env-absent",
        default=",".join(DEFAULT_ENV_ABSENT),
        help="Comma-separated list of environment variables that must not be set. Entries ending in '_' are prefixes.",
    )
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--with-fixes", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--for-exact", action="store_true", help=argparse.SUPPRESS)
    return ap.parse_args(argv)


def model_calls(settings, backend: str = None) -> list:
    return list(BACKENDS[backend or "shipped"])


def as_loaded_state(model) -> dict:
    """Read the kernel backend and chunk sizes from the loaded model's modules."""
    mods = list(model.modules()) if callable(getattr(model, "modules", None)) else [model]
    found = {"kernel_backend": set(), "chunk": set(), "opm_chunk": set()}
    for m in mods:
        opm = "OuterProduct" in type(m).__name__
        d = getattr(m, "__dict__", {})
        for attr in ("_kernel_backend", "kernel_backend"):
            if attr in d:
                found["kernel_backend"].add(repr(d[attr]))
        for attr in ("_chunk_size", "chunk_size", "chunk"):
            if attr in d:
                found["opm_chunk" if opm else "chunk"].add(repr(d[attr]))
    return {k: ("|".join(sorted(v)) if v else "unread") for k, v in found.items()}


def settings_line(backend: str, calls: list, state: dict, attn_state: dict = None) -> str:
    made = " ".join(f"{n}({v!r})" for n, v in calls) if calls else "none"
    line = (
        f"SETTINGS backend={backend or 'shipped'} model_calls={made} "
        f"kernel_backend={state['kernel_backend']} chunk={state['chunk']} opm_chunk={state['opm_chunk']}"
    )
    if attn_state is not None:
        from .attn import words as _attn_words

        line += " " + _attn_words(attn_state, forward=True)
    return line


def load_model(
    hf_repo: str,
    device: str = "cuda",
    settings=None,
    det_level: int = 0,
    backend: str = None,
    no_lm_dropout: bool = False,
):
    """Load upstream's model in eval mode and configure it for `backend`."""
    from transformers.models.esmfold2.modeling_esmfold2 import ESMFold2Model
    from . import det as _det

    kw = {}
    if no_lm_dropout or _det.level(det_level) >= 2:
        from transformers.models.esmfold2.configuration_esmfold2 import ESMFold2Config

        config = ESMFold2Config.from_pretrained(hf_repo)
        _det.apply_config(config, 2)
        kw["config"] = config
    model = ESMFold2Model.from_pretrained(hf_repo, **kw).to(device).eval()
    for name, value in model_calls(settings, backend):
        getattr(model, name)(value)
    return model


class Outcome:
    """Record a prediction loop's progress, saved to `path` after every change."""

    def __init__(self, items, path: str = None):
        self.n_items = len(items)
        self.items_complete: list = []
        self.current: dict = None
        self.item_failed: dict = None
        self.n_predictions = 0
        self.path = path
        self.save()

    def start(self, item_id: str, seed=None) -> None:
        self.current = {"id": item_id, "seed": None if seed is None else int(seed)}
        self.save()

    def fold_done(self, k: int) -> None:
        self.n_predictions += int(k)
        self.save()

    def item_done(self, item_id: str) -> None:
        self.items_complete.append(item_id)
        self.current = None
        self.save()

    def fail(self, exc: BaseException) -> None:
        self.item_failed = dict(self.current or {"id": None, "seed": None}, error=f"{type(exc).__name__}: {exc}"[:1000])
        self.save()

    def as_dict(self) -> dict:
        return {
            "n_items": self.n_items,
            "items_complete": list(self.items_complete),
            "current": self.current,
            "item_failed": self.item_failed,
            "n_predictions": self.n_predictions,
        }

    def save(self) -> None:
        if not self.path:
            return
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self.as_dict(), fh)
        os.replace(tmp, self.path)


def read_outcome(path: str):
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def pass_summary(outcome, exit_code: int) -> dict:
    """Summarize a progress record as complete, incomplete or failed."""
    if not outcome:
        return {
            "pass_status": "complete" if exit_code == 0 else "failed",
            "n_items": None,
            "n_items_complete": 0,
            "items_complete": [],
            "item_failed": None,
        }
    complete = list(outcome.get("items_complete") or [])
    failed = outcome.get("item_failed")
    n_items = outcome.get("n_items")
    if failed is None and (exit_code != 0 or (n_items is not None and len(complete) < n_items)):
        cur = outcome.get("current") or {"id": None, "seed": None}
        failed = dict(
            cur,
            error=f"the process ended (exit code {exit_code}) during this prediction"
            if cur.get("id")
            else f"the process ended (exit code {exit_code}) before its next prediction",
        )
    if failed is None and exit_code == 0:
        status = "complete"
    else:
        status = "incomplete" if complete else "failed"
    return {
        "pass_status": status,
        "n_items": n_items,
        "n_items_complete": len(complete),
        "items_complete": complete,
        "item_failed": failed,
    }


def incomplete_of(summary: dict) -> Optional[str]:
    if summary.get("pass_status") == "complete":
        return None
    return (
        f"{summary.get('n_items_complete') or 0}/"
        f"{summary.get('n_items') if summary.get('n_items') is not None else '?'}"
    )


def pass_line(summary: dict) -> str:
    """Describe an incomplete or failed pass in one line."""
    f = summary.get("item_failed") or {}
    where = (
        f"{f.get('id')}" + (f" s{f['seed']}" if f.get("seed") is not None else "")
        if f.get("id")
        else "before the first prediction"
    )
    return (
        f"pred {summary['pass_status'].upper()}: {summary['n_items_complete']}/{summary.get('n_items')} complexes "
        f"complete; failed ({where}): {f.get('error')}"
    )


def empty_cuda_cache() -> bool:
    torch = sys.modules.get("torch")
    cuda = getattr(torch, "cuda", None) if torch is not None else None
    if cuda is None or not cuda.is_available():
        return False
    cuda.empty_cache()
    return True


ITEM_WALL = "time of the builder.fold() call alone, including its own featurization, one per (input, seed)"


def _undo_fused(model, settings) -> None:
    for name, _ in model_calls(settings, "fused"):
        getattr(model, name)(getattr(settings, name.removeprefix("set_")))
    print(
        f"{PREFIX} WARNING: the next prediction is too large for the fused backend, so it will differ from exact "
        "mode's.",
        file=sys.stderr,
    )


def fold_for_exact(fold, settings, model, *args, **kwargs):
    """Fold with upstream's fused backend, or with its default one if the fused one runs out of memory."""
    for name, value in model_calls(settings, "fused"):  # An earlier input may have undone these.
        getattr(model, name)(value)
    try:
        return fold(model, *args, **kwargs)
    except sys.modules["torch"].cuda.OutOfMemoryError:
        if "fused" not in as_loaded_state(model)["kernel_backend"]:
            raise
    _undo_fused(model, settings)
    empty_cuda_cache()
    return fold(model, *args, **kwargs)


def warn_of_overflow(model, _args, given: dict, avoid=None) -> None:
    """Warn if a fold is too large for the 32-bit offsets of upstream's fused pair-bias kernel.

    If `avoid` holds the run's settings, switch to upstream's default backend instead.
    """
    tokens, samples = given["token_attention_mask"].shape[-1], given.get("num_diffusion_samples") or 1
    overflows = max(samples - 1, 1) * tokens**2 * 256 > 2**31 - 1
    if overflows and avoid:
        _undo_fused(model, avoid)
    elif overflows:
        print(
            f"{PREFIX} WARNING: with {tokens} tokens and {samples} sample(s), --backend fused may crash or produce "
            "incorrect samples without an error. Use --mode exact or omit --backend.",
            file=sys.stderr,
            flush=True,
        )


def fold_past_oom(model, builder, items, *args, outcome: Outcome, try_alone=lambda: None, **kwargs) -> None:
    """Fold inputs, skipping those that run out of memory, then raise if any did."""
    if "stage_dir" in kwargs:  # `--mode off` must not import opt_core.
        is_oom = lambda error: type(error).__name__ == "OutOfMemoryError"
    else:
        from opt_core.oom import is_oom
    short, failed_captures = [], []
    if "ef2_opt" in sys.modules and (graph := getattr(getattr(sys.modules.get("torch"), "cuda", None), "graph", None)):

        def leave(self, *error, theirs=graph.__exit__):  # Track graph captures whose `__exit__` raised.
            failed_captures.append(self)
            theirs(self, *error)
            failed_captures.pop()

        graph.__exit__ = leave
    while items:
        try:
            fold_items(model, builder, items, *args, outcome=outcome, **kwargs)
            break
        except Exception as error:
            # Failed graph captures can spoil later folds.
            if not is_oom(error) or failed_captures or outcome.current is None:
                raise
            # Retry in a new process, but not once an input has been skipped, so that at most one restart is wasted.
            if outcome.items_complete and not short:
                with contextlib.suppress(OSError):
                    try_alone()
            short.append(outcome.current["id"])
            items = items[[item["id"] for item in items].index(short[-1]) + 1 :]
            if not items and len(short) == 1:
                raise
            print(
                f"{report.PREFIX} FAILED: {short[-1]} ran out of memory "
                f"({str(error).partition('. ')[0] or type(error).__name__}). Continuing with any remaining inputs.",
                file=sys.stderr,
                flush=True,
            )
        report.graphs_clear()
        # Also drop the failed input's buffers and any unfinished graph warm-up.
        if graphs := sys.modules.get("ef2_opt"):
            graphs.drop_graphs_before_a_configure()
        empty_cuda_cache()
    if short:
        raise RuntimeError(f"{len(short)} input(s) ran out of memory: {', '.join(short)}")


def fold_items(
    model,
    builder,
    items,
    settings,
    variant: str,
    out_dir: str,
    seeds=None,
    det: int = 0,
    log=print,
    writer=None,
    stage_dir: str = None,
    device: str = "cuda",
    outcome: Outcome = None,
) -> int:
    """Fold each input with each seed, and write or stage the results.

    Returns the number of predictions.
    """
    from esmfold2_opt import inputs, outputs, peakmem, phases

    use_msa = variant == "full_msa"
    kw = settings.fold_kwargs(det=int(det))
    gpu_name = _gpu_name()
    boundaries = phases.install(model)
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        log(phases.boundary_line(boundaries))
    graphgen = report.graphgen_install(model)
    n = 0
    try:
        for item in items:
            if outcome is not None:
                outcome.start(item["id"])
            spi = inputs.build_spi(item, use_msa, settings.msa_read_depth, settings.msa_remove_insertions)
            depths = inputs.msa_depths(spi)
            nds = inputs.item_samples(item, kw["num_diffusion_samples"])
            # No seeds given: one unseeded fold, as upstream does by default.
            item_seeds = seeds or (
                inputs.item_seeds(item, settings.seeds) if (settings.seeds or item.get("seeds")) else [None]
            )
            if report.cache_scope() == "input":
                report.cache_clear()
                report.graphgen_arm(item["id"])
            for seed in item_seeds:
                seed = None if seed is None else int(seed)
                if outcome is not None:
                    outcome.start(item["id"], seed)
                c0 = report.cache_counts()
                l0 = report.leverfold_counts()
                for note in phases.begin():
                    log(note)
                peakmem.begin()
                t1 = time.perf_counter()
                # Time only the fold() call.
                res = builder.fold(model, spi, seed=seed, complex_id=item["id"], **dict(kw, num_diffusion_samples=nds))
                wall = time.perf_counter() - t1
                pk_alloc, pk_reserved = peakmem.peak()  # Read the peak before anything else allocates.
                c1 = report.cache_counts()
                if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                    sys.stderr.write(report.cache_line(item["id"], seed, c0, c1) + "\n")
                sys.stderr.flush()
                lf = report.leverfold_line(item["id"], seed, l0, report.leverfold_counts())
                if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                    if lf:
                        sys.stderr.write(lf + "\n")
                        sys.stderr.flush()
                # After timing, get the token features needed to write the results.
                feats, aux = builder.prepare_input(spi, seed=0, device=getattr(model, "device", device))
                if writer is not None:
                    rows = writer(item, seed, res, depths, feats, wall)
                    k = len(rows)
                else:
                    k = len(outputs.stage_result(stage_dir, item, variant, seed, res, depths, feats, wall, gpu_name))
                n += k
                if outcome is not None:
                    outcome.fold_done(k)
                if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                    log(f"fold {item['id']} s{seed} samples={k} {wall:.2f}s")
                else:
                    log(f"Predicted {item['id']}{'' if seed is None else f' (seed {seed})'} in {wall:.1f} s.")
                phase_line, phase_notes = phases.line(item["id"], seed, wall)
                if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                    log(phase_line)
                for note in phase_notes:
                    log(note)
                # Free this fold's tensors before emptying the cache, so they are not alive during the next fold.
                del res, feats, aux
                empty_cuda_cache()
                if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                    for pl in peakmem.lines(item["id"], seed, pk_alloc, pk_reserved, peakmem.resident()):
                        log(pl)
            if outcome is not None:
                outcome.item_done(item["id"])
    except BaseException as e:
        if outcome is not None:
            outcome.fail(e)
        raise
    finally:
        if graphgen is not None:
            graphgen.remove()
    return n


def _gpu_name() -> str:
    try:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:  # noqa: BLE001
        return "unknown"


def run(a) -> int:
    t0 = time.perf_counter()
    env_absent = tuple(x for x in a.env_absent.split(",") if x)
    proof = env_proof(env_absent)  # Check the inherited environment before importing torch.
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(
            f"{PREFIX} ENV-CLEAN ok: absent={','.join(env_absent)} kit_modules=none kit_dirs=none "
            f"no_user_site={proof['no_user_site']}",
            file=sys.stderr,
            flush=True,
        )
    from esmfold2_opt import det as _det, inputs, outputs, settings as _settings

    st = _settings.from_json(a.settings_json)
    lv = _det.level(a.det)
    if lv:
        _det.apply_env()  # Apply before torch is imported.
    import torch  # noqa: F401

    _det.settle_arctan()
    if lv:
        _det.apply_torch()
    from esmfold2_opt import attn as _attn

    def refuse(why, attn_state):
        print(report.not_active_line(why), file=sys.stderr, flush=True)
        return report.EXIT_NOT_ACTIVE

    pre = _attn.state(load=True)
    why = _attn.require_refusal(pre)
    if why:
        return refuse(why, pre)
    # Load and run the model through upstream's API only.
    from esm.models.esmfold2.processor import ESMFold2InputBuilder

    no_lm_dropout = a.with_fixes and st.lm_dropout == 0
    model = load_model(a.hf_repo, a.device, st, det_level=lv, backend=a.backend, no_lm_dropout=no_lm_dropout)
    if a.with_fixes:  # `fast` or `big` mode fell back to upstream's code, and keeps its fixes of upstream's bugs.
        from . import modified_residues, nan_atom, stray_hydrogens

        inputs.MENDS = True
        nan_atom.install()
        stray_hydrogens.install()
        if getattr(model, "msa_encoder", None) is not None and hasattr(model, "register_forward_hook"):
            modified_residues.install(model)
    builder = ESMFold2InputBuilder()
    if a.for_exact:
        builder.fold = functools.partial(fold_for_exact, builder.fold, st)
    t_load = time.perf_counter() - t0
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(report.ready_line(a.variant, t_load), file=sys.stderr, flush=True)
    state = as_loaded_state(model)
    attn_state = _attn.state(model)
    if _attn.failing_words(attn_state) or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(
            f"{PREFIX} {settings_line(a.backend, model_calls(st, a.backend), state, attn_state)}",
            file=sys.stderr,
            flush=True,
        )
    why = _attn.require_refusal(attn_state)
    if why:
        return refuse(why, attn_state)
    _attn.warn_of_slow_paths(PREFIX, attn_state)
    if a.backend == "fused" and hasattr(model, "register_forward_pre_hook"):
        model.register_forward_pre_hook(lambda *call: warn_of_overflow(*call, a.for_exact and st), with_kwargs=True)
    items = inputs.load(a.input)
    seeds_cli = [int(s) for s in a.seeds.split(",")] if a.seeds else None
    stage_dir = a.stage_dir or os.path.join(a.out_dir, outputs.STAGE_DIRNAME)
    outcome = Outcome(items, path=os.path.join(stage_dir, outputs.PROGRESS_NAME))
    n, rc = 0, 0
    try:
        fold_past_oom(
            model,
            builder,
            items,
            st,
            a.variant,
            a.out_dir,
            seeds=seeds_cli,
            det=lv,
            stage_dir=stage_dir,
            device=a.device,
            log=lambda s: print(f"{PREFIX} {s}", file=sys.stderr, flush=True),
            outcome=outcome,
        )
        n = outcome.n_predictions
    except BaseException:
        rc = 1
        raise
    finally:
        summary = pass_summary(outcome.as_dict(), rc)
        if summary["pass_status"] == "complete":
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                print(
                    f"{PREFIX} DONE predictions={n} items={len(items)} out_dir={a.out_dir}", file=sys.stderr, flush=True
                )
        else:
            print(f"{PREFIX} {pass_line(summary)}", file=sys.stderr, flush=True)
    return 0


def main(argv=None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
