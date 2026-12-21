#!/usr/bin/env python
"""Faster drop-in replacement for `chrombpnet pred_bw`.

Usage:
    pred_bw_fast.py [-cm MODEL] [-cmb MODEL] [-bm MODEL] -r REGIONS -g GENOME.fa -c CHROM_SIZES -op PREFIX [-bs N] [-os STATS] [-bw OBSERVED.bw]

Writes a JSON run record to the path in CHROMBPNET_FASTKIT_RECORD, or else to a temporary file.

The bigWig has upstream's block layout, and the metrics use upstream's arithmetic. As in upstream,
the -os stats file ends up with the last model's stats.
"""

import os, sys, json, argparse, contextlib, errno
import time as _time_p

_T_PROC0 = _time_p.time()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# The Triton forward pass (K1) lives in opt/kit/torch.
_BASE_KIT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "kit")
if not os.path.isdir(os.path.join(_BASE_KIT, "torch", "chrombpnet_k1")):
    raise SystemExit("[pred_bw_fast] ERROR: incomplete installation: %s/torch/chrombpnet_k1 is missing." % _BASE_KIT)
from chrombpnet_fastkit import malloc_env as _malloc_env

_MALLOC_STAMP = _malloc_env.ensure()
from chrombpnet_fastkit._oom import is_oom
from chrombpnet_fastkit import png_workers as _png_workers

ap = argparse.ArgumentParser()
ap.add_argument("-cm", "--chrombpnet-model", default=None)
ap.add_argument("-r", "--regions", default=None)
ap.add_argument("-g", "--genome", required=True)
ap.add_argument("-c", "--chrom-sizes", required=True)
ap.add_argument("-op", "--output-prefix", default=None)
ap.add_argument("-bs", "--batch-size", type=int, default=64)
ap.add_argument("-os", "--output-prefix-stats", default=None)
ap.add_argument(
    "-bw",
    "--bigwig",
    default=None,
    help="Observed bigWig. If provided, the predictions (.h5) and metrics are also written",
)
ap.add_argument("-t", "--tqdm", type=int, default=1)
ap.add_argument("-d", "--debug-chr", nargs="+", default=None)
ap.add_argument("-bm", "--bias-model", default=None)
ap.add_argument("-cmb", "--chrombpnet-model-nb", default=None)
ap.add_argument(
    "--items",
    default=None,
    help=(
        "Predict several regions files in one run. Replaces -r, -op and -os. Each line is: "
        "regions<TAB>output_prefix[<TAB>stats]"
    ),
)
args = ap.parse_args()
# Models in upstream's order with its output suffixes, as in predict_to_bigwig.main.
_MODELS = [
    (p, sfx)
    for p, sfx in (
        (args.chrombpnet_model_nb, "_chrombpnet_nobias"),
        (args.chrombpnet_model, "_chrombpnet"),
        (args.bias_model, "_bias"),
    )
    if p
]
if not _MODELS:
    sys.exit("[pred_bw_fast] ERROR: no input model provided. At least one of -bm, -cm, -cmb is required.")
if args.debug_chr:
    sys.exit(
        "[pred_bw_fast] ERROR: -d/--debug-chr is not supported; it also fails in the original ChromBPNet 1.0.1. "
        "Filter the regions file by chromosome instead."
    )
_EXTRA = [m for m in _MODELS if m[1] != "_chrombpnet"]  # The -cmb and -bm models, which run in TensorFlow.
os.environ.setdefault("CUDA_CACHE_MAXSIZE", str(4 << 30))  # Larger JIT cache for TensorFlow kernels.
_RECORD_PATH = os.environ.get("CHROMBPNET_FASTKIT_RECORD") or None  # Run record path. None means a temporary file.
_RECORD = {"kit": "chrombpnet_fastkit", "items": []}


def _write_record():
    """Atomically write the run record as one JSON document."""
    global _RECORD_PATH
    if _RECORD_PATH is None:
        import tempfile as _tf_rec

        _fd_rec, _RECORD_PATH = _tf_rec.mkstemp(prefix="pred_bw_fast_record_", suffix=".json")
        os.close(_fd_rec)
        _RECORD["bare_run"] = True
    with open(os.open(_RECORD_PATH + ".tmp", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as _fh_rec:
        json.dump(_RECORD, _fh_rec, indent=1, default=str)
    os.replace(_RECORD_PATH + ".tmp", _RECORD_PATH)
    return _RECORD_PATH


def _refuse_mode(reason):
    """Report why an optimization cannot run, then exit with code 3."""
    print(
        f"[pred_bw_fast] ERROR: {reason}. If you trust the model file, use --mode off to run the original ChromBPNet.",
        flush=True,
    )
    _RECORD["refused"] = reason
    _write_record()
    raise SystemExit(3)


# Helpers for multi-item mode (--items).
def _multi_refuse(reason):
    sys.stdout.write("[pred_bw_fast] ERROR: --items: %s\n" % reason)
    sys.stdout.flush()
    sys.stderr.flush()
    sys.exit(3)


_MULTI_REFUSED = (
    "-r", "--regions", "-op", "--output-prefix", "-os", "--output-prefix-stats", "-bm", "--bias-model", "-cmb",
    "--chrombpnet-model-nb", "-d", "--debug-chr",
)


def _read_items(path):
    items = []
    seen = set()
    with open(path) as fh:
        for ln, line in enumerate(fh, 1):
            s = line.rstrip("\n")
            if not s.strip() or s.lstrip().startswith("#"):
                continue
            cols = s.split("\t")
            if len(cols) < 2 or not cols[0] or not cols[1]:
                _multi_refuse("%s, line %d: expected regions<TAB>output_prefix[<TAB>stats]" % (path, ln))
            if cols[1] in seen:
                _multi_refuse("output prefix %s appears twice in %s" % (cols[1], path))
            if not os.path.isfile(cols[0]):
                _multi_refuse("regions file %s (line %d) not found" % (cols[0], ln))
            seen.add(cols[1])
            items.append((cols[0], cols[1], (cols[2] if len(cols) > 2 and cols[2] else None)))
    if not items:
        _multi_refuse("%s lists no regions files" % path)
    return items


_MULTI_CTX = None
if args.items:
    for _f in _MULTI_REFUSED:
        if _f in sys.argv[1:]:
            _multi_refuse("%s cannot be used with --items. Run one command per regions file." % _f)
    _ITEMS = _read_items(args.items)
    _MULTI_CTX = {"n_items": len(_ITEMS), "items_file": os.path.abspath(args.items)}
    args.regions, args.output_prefix, args.output_prefix_stats = _ITEMS[0]
else:
    if not args.regions or not args.output_prefix:
        sys.exit("[pred_bw_fast] ERROR: -r/--regions and -op/--output-prefix are required, unless --items is given.")
    _ITEMS = [(args.regions, args.output_prefix, args.output_prefix_stats)]
# The shell does not expand ~ in --flag=~/path or in an --items file.
_ITEMS = [(r, *(os.path.expanduser(p) if p and "/" in p else p for p in outputs)) for r, *outputs in _ITEMS]
for _, *_outputs in _ITEMS:
    for _path in filter(None, _outputs):
        with contextlib.suppress(OSError):
            os.makedirs(os.path.dirname(_path), exist_ok=True)
# Start the plot workers and bigWig writer early so their imports overlap the model load.
_PNG_WORKERS = _png_workers.start() if args.bigwig else None
import chrombpnet_fastkit as _kit_ps

_WRITER_PS = _kit_ps.prespawn_writer()
# Stop the plot workers and writer at an early exit, or they print tracebacks.
import atexit

atexit.register(_png_workers.stop)
atexit.register(_kit_ps.stop_prespawned_writer)
import numpy as np, pandas as pd
import time as _time_c

_t_ki = _time_c.time()
import chrombpnet_fastkit as kit
from chrombpnet_fastkit import fasta_index, model_shape, stock_source

_INDEX_CHECK = fasta_index.start_check(args.genome)
_T_KIT_IMPORT = _time_c.time() - _t_ki
_T_IMPORT_TF = None
# Choose the forward implementation and defaults for the detected GPU class.
from chrombpnet_fastkit import fastdefault as _fd

_FD = _fd.resolve(kit_root=_BASE_KIT, has_cm=bool(args.chrombpnet_model))
if _FD.get("k1_wanted") and not args.chrombpnet_model:
    _FD.update(k1_wanted=False, native_dilation=False, batch_pin=None)
if _FD.get("k1_wanted") and _FD["forward"] != "k1":
    # The decision to fall back must not depend on the model file, which may be untrusted.
    _why = next(
        (s for s in _FD.get("skipped") or [] if str(s).startswith("the custom kernels cannot start")),
        _FD.get("forward_reason"),
    )
    kit.warn(
        f"running the model in TensorFlow, which is slower and can run code stored in the model file. Reason: {_why}"
    )
    _FD.update(native_dilation=False, batch_pin=None)
for _m, _ in _MODELS:
    if os.path.exists(_m) and os.path.exists(_read := os.path.abspath(_m)) and not os.path.samefile(_m, _read):
        kit.warn(
            f"{_m} has '..' after a symbolic link, so the model may be read from {_read}. Give a path without '..'."
        )
# The -cmb and -bm models use TensorFlow. K1 handles only the -cm model.
_TF_FORWARD = _FD["forward"] if _FD["forward"] != "k1" else "tf_function"
if _FD["forward"] == "k1" and not args.chrombpnet_model:
    _why = "the custom kernels are not used: they run only the -cm model, and -cmb and -bm run in TensorFlow"
    _FD["forward"] = _TF_FORWARD
    _FD["forward_reason"] = _why + " | " + _FD["forward_reason"]
    _FD["skipped"].append(_why)
if _edited := stock_source.edited_function(bool(args.bigwig), own_kernels=_FD["forward"] == "k1"):
    _why = (
        f"the installed {_edited} differs from ChromBPNet 1.0.1, and the speed-ups would ignore that change (to use "
        "them, reinstall chrombpnet from the archive in the stock/ folder)"
    )
    if not _RECORD_PATH:  # Only chrombpnet-opt can fall back to upstream.
        _refuse_mode(_why)
    _RECORD["use_stock"] = _why
    _write_record()
    raise SystemExit(3)
if _edited := stock_source.edited_outside_functions():
    kit.warn(
        f"the installed {_edited} differs from ChromBPNet 1.0.1, and the speed-ups may ignore that change. If it "
        "should affect the outputs, use --mode off."
    )
# Keep TensorFlow from reserving all GPU memory, since torch shares the device.
if _FD["forward"] == "k1" and _EXTRA and not os.environ.get("TF_FORCE_GPU_ALLOW_GROWTH"):
    os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
if _FD["forward"] != "k1" or _EXTRA:
    _t_tf = _time_c.time()
    import tensorflow as _tf_probe

    _T_IMPORT_TF = _time_c.time() - _t_tf
_REBUILT = None


def _use_tensorflow(reason):
    """Run the -cm model in TensorFlow. The file may be untrusted, so Keras's own loader must not read it."""
    global _REBUILT
    from chrombpnet_fastkit import plain_model

    if "CHROMBPNET_DET_SEED" not in os.environ:
        os.environ.setdefault("TF_CUDNN_USE_AUTOTUNE", "0")  # Otherwise results can be wrong on a shared GPU.
    try:
        config = plain_model.read_config(args.chrombpnet_model)
        kit.warn(f"running the model in TensorFlow, which is slower. Reason: {reason}")
        _REBUILT = plain_model.build(config, args.chrombpnet_model)
    except (LookupError, TypeError, ValueError) as e:
        _refuse_mode(f"{reason}. The model can't be rebuilt for TensorFlow either ({e})")
    _FD["forward"] = "keras_predict_fileorder"
    _FD["skipped"].append(reason)


if _FD["forward"] == "k1":
    if _why := model_shape.refusal(args.chrombpnet_model, _FD["compute_cap"], args.batch_size):
        _use_tensorflow(_why)
if _FD["forward"] == "k1":
    if "CHROMBPNET_DET_SEED" in os.environ and (
        _new := ", ".join(model_shape.inexact(args.chrombpnet_model, _FD, args.batch_size))
    ):
        kit.warn(
            f"with {_new}, the -cm model's predictions in --mode exact can differ from the original's by rounding. If "
            "you trust the model file, use --mode off --det 1 to run the original ChromBPNet."
        )
    if not model_shape.has_stock_lambda(args.chrombpnet_model):
        kit.warn(
            "the code in the -cm model's Lambda layer is not recognized, and is assumed to be ChromBPNet's usual "
            "logsumexp. If you changed that layer, the counts and the track will be wrong."
        )
    _K1_NOBIAS, _K1_BIAS = model_shape.parts(args.chrombpnet_model)
_FORWARD = _FD["forward"]
_ND = bool(_FD["native_dilation"]) if _FORWARD != "k1" else False
# Tell `kit.predict_pipelined` how to handle the last partial batch.
os.environ["CHROMBPNET_FASTKIT_TAIL"] = _FD["tail"]
os.environ["CHROMBPNET_FASTKIT_TAIL_SOURCE"] = _FD["tail_reason"]
# Set CUDA_MODULE_LOADING as torch would, but before threads that read the environment start.
if _FORWARD == "k1":
    os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
_PRE = None
# Import the metrics and plotting modules on a background thread.
if (
    _FD.get("forward") in ("k1", "tf_function", "keras_predict_fileorder")
    and os.environ.get("K1_PREIMPORT", "1") != "0"
):
    try:
        import importlib.util as _ilu0

        _pre_py = os.path.join(_BASE_KIT, "torch", "chrombpnet_k1", "_preimport.py")
        _spec0 = _ilu0.spec_from_file_location("_kit_preimport", _pre_py)
        _PRE = _ilu0.module_from_spec(_spec0)
        _spec0.loader.exec_module(_PRE)
        _PRE.start()
    except Exception as _e:
        if is_oom(_e):
            raise
        _PRE = None
        kit.warn("could not import modules in the background (%s), so the run takes a little longer." % repr(_e)[:160])
if _FD.get("batch_pin") and args.batch_size > _FD["batch_pin"]:
    print(
        f"[pred_bw_fast] Reducing the batch size from {args.batch_size} to {_FD['batch_pin']}, which is "
        f"faster on the {_FD['gpu_class']}.",
        flush=True,
    )
    args.batch_size = _FD["batch_pin"]
_CACHES = {}
_t_in = _time_c.time()
fasta_index.update(args.genome, _INDEX_CHECK)
_FD["process_terms_s"] = {
    "kit_import": round(_T_KIT_IMPORT, 3),
    "import_tf": (round(_T_IMPORT_TF, 3) if _T_IMPORT_TF is not None else "skipped (TensorFlow is not needed)"),
}
if _FD["gpu_class"] == "unknown" and (_FORWARD == "k1" or _FD["native_dilation"]):
    print("[pred_bw_fast] NOTE: the speed-ups have not been tested on this type of device.", flush=True)
if _RECORD_PATH is None:  # When chrombpnet-opt sets the record path, it prints these notes itself.
    for _note in _FD["skipped"]:
        print("[pred_bw_fast] NOTE: " + _note, flush=True)
_TF_ND = bool(_FD["native_dilation"])
if _FORWARD == "k1":
    # Import the Triton-based K1 forward used for the -cm model.
    import sys, time

    # Put the kit's `torch` directory first on sys.path so other paths cannot shadow it.
    _own = os.path.join(_BASE_KIT, "torch")
    _envdir = os.environ.get("CHROMBPNET_K1_DIR", "")
    _cands = [c for c in (_own, _envdir) if c and os.path.isdir(os.path.join(c, "chrombpnet_k1"))]
    for cand in reversed(_cands):
        sys.path.insert(0, cand)
    try:
        import torch, triton, bpnetlite
        from chrombpnet_k1 import apply as _probe_apply
    except BaseException as e:
        if is_oom(e) or isinstance(e, (SystemExit, KeyboardInterrupt)):
            raise
        _refuse_mode(f"the custom Triton kernels could not be imported ({type(e).__name__}: {str(e)[:160]})")
if _FORWARD == "k1":
    from chrombpnet_k1 import apply as k1_apply, predict as k1_predict, cache_witness as k1_cache_witness
    import chrombpnet_k1 as _k1mod

    _k1_imported_dir = os.path.dirname(os.path.dirname(os.path.abspath(_k1mod.__file__)))
    if os.path.isdir(os.path.join(_own, "chrombpnet_k1")) and os.path.realpath(_k1_imported_dir) != os.path.realpath(
        _own
    ):
        raise SystemExit(
            f"[pred_bw_fast] ERROR: expected chrombpnet_k1 in {os.path.realpath(_own)}, but it was imported from "
            f"{_k1_imported_dir}. Check PYTHONPATH and CHROMBPNET_K1_DIR."
        )
    _FD["k1_package_imported_from"] = _k1_imported_dir
    _FD["k1_package_here_first"] = os.path.realpath(_k1_imported_dir) == os.path.realpath(_own)
    _CACHES["k1"] = "from %s (bundled copy: %s)" % (
        _FD.get("k1_package_imported_from"),
        _FD.get("k1_package_here_first"),
    )
    try:  # Load and warm up the K1 model.
        _FD["k1_first_process_terms_s"] = _fd.k1_first_process_terms(None, None)
        t0 = time.time()
        k1, apply_stamp = k1_apply(_K1_BIAS, _K1_NOBIAS, precision=_FD["precision"], tc_tile=_FD.get("tc_tile"))
        apply_s = time.time() - t0
        _FD["k1_first_process_terms_s"]["apply_after_prewarm"] = round(apply_s, 3)
        if k1.may_overflow:
            kit.warn(
                "the -cm model has huge, infinite or NaN weights, so it runs on slower fp32 kernels. As in the "
                "original ChromBPNet, its predictions may be NaN or infinite."
            )
        import pandas as pd

        kb = min(args.batch_size, 256) if _EXTRA else args.batch_size
        if kb > 1024:  # Stay within the kernels' int32 index range.
            print(
                f"[pred_bw_fast] Reducing the batch size from {kb} to 1024, the largest that "
                "the custom kernels support.",
                flush=True,
            )
            kb = 1024
        _wu = {}
        if _FD["warmup"]:
            _t = time.time()
            k1_predict(
                k1, np.zeros((kb, kit.INPUTLEN if hasattr(kit, "INPUTLEN") else 2114, 4), dtype=np.int8), batch_size=kb
            )
            _wu = {"shapes": [kb], "inputlen": 2114, "s": time.time() - _t}
    except BaseException as _e:
        if is_oom(_e) or isinstance(_e, (SystemExit, KeyboardInterrupt)):
            raise
        if _PRE is not None:
            _PRE.join(timeout=60)  # Don't import TensorFlow while that thread is importing.
        _FORWARD = "keras_predict_fileorder"
        _use_tensorflow(
            f"the custom Triton kernels did not start on this machine ({_FD['gpu_class']}, compute capability "
            f"{_FD.get('compute_cap')}; {type(_e).__name__}: {str(_e)[:200]})"
        )
if _FORWARD == "k1":
    _k1_dir = apply_stamp.get("cache_dir")
    _k1_ref = {}
    if _k1_dir and os.path.isdir(_k1_dir):
        for _r, _, _fs in os.walk(_k1_dir):
            for _f in _fs:
                with contextlib.suppress(OSError):
                    _pp = os.path.join(_r, _f)
                    _k1_ref[os.path.relpath(_pp, _k1_dir)] = (
                        __import__("hashlib").sha256(open(_pp, "rb").read()).hexdigest()
                    )
    _CACHES["triton"] = (
        "before the run: %s"
        % str(k1_cache_witness(apply_stamp.get("cache_dir"), apply_stamp.get("cache_entries_at_apply")))[:40]
    )


def _load_if_other_length(path):
    """Load a model early if it may not predict 1000 bases, since the outputs are laid out by its length."""
    try:
        if set(model_shape.profile_lengths(path)) <= {1000}:
            return None
    except (LookupError, TypeError):
        return None
    from chrombpnet.evaluation.make_bigwigs.predict_to_bigwig import load_model_wrapper

    model = load_model_wrapper(path)
    assert model.output_shape[0][1] % 2 == 0, "the model must predict an even number of bases"
    return model


def _run_model(_model, _sfx, _route, _nd, _primary):
    """Run one model on the current item.

    Returns (expected_outputs, record_path).
    """
    global _PRE
    _ov_fits = None
    prefix = args.output_prefix + _sfx
    _OV = None
    _loaded = _REBUILT if _sfx == "_chrombpnet" else None
    if _route != "k1" and not _loaded:
        _loaded = _load_if_other_length(_model)
    if args.bigwig:
        from chrombpnet_fastkit import metrics_overlap as _mo

        _ov_df = pd.read_csv(args.regions, sep="\t", names=kit.NARROWPEAK_SCHEMA)
        _T_ov = {}
        # Drop regions whose input window leaves the chromosome, as in bigwig_helper.get_seq.
        _FD["process_terms_s"]["inputs_open"] = round(_time_c.time() - _t_in, 3)
        _c = _ov_df["start"].astype(int) + _ov_df["summit"].astype(int)
        _width = model_shape.input_length(_model)
        _ov_fits = kit.Genome(args.genome).windows_ok(_ov_df["chr"].values, _c.values - _width // 2, _width)
        _ov_dropped = int((~_ov_fits).sum())
        if _ov_dropped:
            print(
                f"[pred_bw_fast] Skipping {_ov_dropped} region(s) whose input window is not inside a chromosome. The "
                f"metrics use the other {int(_ov_fits.sum())}.",
                flush=True,
            )
        _ov_df = _ov_df[_ov_fits].reset_index(drop=True)
        # Skip such an item before the metrics thread starts, which would keep its memory.
        if _MULTI_CTX and (_lacking := set(_ov_df["chr"]) - dict(kit.read_chrom_sizes(args.chrom_sizes)).keys()):
            raise kit.UnusableRegions(f"The chromosome {min(_lacking)!r} in the regions file is not in the -c file.")
        _length = _loaded.output_shape[0][1] if _loaded else 1000
        _OV = _mo.MetricsOverlap(args.bigwig, _ov_df, _length, prefix, h5_workers=8, timings=_T_ov)
        if _name := min(set(_ov_df["chr"]) - _OV.rd.chrom_id.keys(), default=None):
            kit.warn(
                f"the chromosome {_name!r} in the regions file is not in the -bw file. As in the original ChromBPNet, "
                "the command will write the bigWig and then fail. Remove those regions, or leave out -bw."
            )
    if os.path.isdir(args.output_prefix_stats or ""):
        kit.warn(
            f"-os takes the name of a file, and {args.output_prefix_stats} is a folder. The command will write "
            "the bigWig and then fail."
        )
    if _route == "k1":
        _st = {"first_batch_s": None, "fstamp": None, "t_fwd": 0.0}

        def k1_forward(Xc):
            t0 = time.time()
            if _st["first_batch_s"] is None:
                lg0, lc0, f0 = k1_predict(k1, Xc[:kb], batch_size=kb)
                _st["first_batch_s"] = time.time() - t0
                if len(Xc) > kb:
                    lg1, lc1, f1 = k1_predict(k1, Xc[kb:], batch_size=kb)
                    lg, lc, fst = np.concatenate([lg0, lg1]), np.concatenate([lc0, lc1]), f1
                else:
                    lg, lc, fst = lg0, lc0, f0
            else:
                lg, lc, fst = k1_predict(k1, Xc, batch_size=kb)
            _st["fstamp"] = fst
            _st["t_fwd"] += time.time() - t0
            return lg, lc

        chunk = 4096 if 4096 % kb == 0 else kb * max(1, 4096 // kb)
        stamp, logits, logcts, used = kit.predict_pipelined(
            _model,
            args.regions,
            args.genome,
            args.chrom_sizes,
            prefix + ".bw",
            batch=kb,
            chunk=chunk,
            max_zooms=10,
            writer="process",
            save_heads=None,
            writer_backend="numpy",
            bigwig_layout="stock",
            stats_file=args.output_prefix_stats,
            forward_fn=k1_forward,
            prefetch=True,
            overlap=_OV,
        )
        fstamp = _st["fstamp"] or {}
        forward_s = _st["t_fwd"]
        first_batch_s = _st["first_batch_s"] or 0.0
        import hashlib as _hl

        stamp.update(
            {
                "forward": "k1 (custom Triton kernels, torch "
                + str(fstamp.get("torch"))
                + ", triton "
                + str(fstamp.get("triton"))
                + ")",
                "apply_s": round(apply_s, 3),
                "first_batch_s": round(first_batch_s, 3),
                "forward_s": round(forward_s, 3),
                "precision": _FD.get("precision"),
                "k1_apply": apply_stamp,
                "k1_forward_stamp": {
                    k: fstamp.get(k) for k in ("ms_per_unit", "batch_size", "padded_rows", "device", "cudnn")
                },
                "md5_logits": _hl.md5(np.ascontiguousarray(np.asarray(logits, dtype=np.float32)).tobytes()).hexdigest(),
                "md5_logcts": _hl.md5(np.ascontiguousarray(np.asarray(logcts, dtype=np.float32)).tobytes()).hexdigest(),
                "k1_cache_witness_content": kit.cache_content_witness(_k1_dir, _k1_ref),
                "k1_triton_cache_form": apply_stamp.get("install_form") or "added to the Triton cache folder",
                "k1_after_job_witness": (
                    k1_cache_witness(
                        apply_stamp.get("cache_dir"),
                        apply_stamp.get("cache_snapshot_at_apply"),
                        apply_stamp.get("compiles_at_apply"),
                        apply_stamp.get("jit_meter_n0", 0),
                    )
                    if callable(k1_cache_witness)
                    else None
                ),
                "k1_cache_relocation": "the paths in the installed entries point to the Triton cache folder",
                "k1_batch": kb,
                "k1_pinned": False,
                "fastdefault": _FD,
                "warmup": _wu,
                "caches": _CACHES,
            }
        )
    else:
        stamp, logits, logcts, used = kit.predict_pipelined(
            _model,
            args.regions,
            args.genome,
            args.chrom_sizes,
            prefix + ".bw",
            batch=args.batch_size,
            chunk=4096,
            max_zooms=10,
            writer="process",
            save_heads=None,
            pad_to_batch=True,
            native_dilation=_nd,
            prefetch=True,
            writer_backend="numpy",
            forward=_route,
            bigwig_layout="stock",
            stats_file=args.output_prefix_stats,
            overlap=_OV,
            warmup=_FD["warmup"],
            fastdefault=_FD,
            caches=_CACHES,
            model=_loaded,
        )
    # Write the predicted regions, as in predict_to_bigwig.main.
    regions_df = pd.read_csv(args.regions, sep="\t", names=kit.NARROWPEAK_SCHEMA)
    _partial = f"{prefix}_preds.bed.partial.{os.urandom(4).hex()}"  # Another job may be checking the finished file.
    kit._PARTIAL_OUTPUTS.append(_partial)
    regions_df[np.asarray(used, dtype=bool)].to_csv(_partial, sep="\t", header=False, index=False)
    os.replace(_partial, prefix + "_preds.bed")
    if _PRE is not None:
        try:
            _PRE.join(timeout=60)
            stamp["preimport"] = {k: v for k, v in _PRE.STATE.items() if k != "thread"}
        except Exception as _e:
            _refuse_mode("importing modules in the background failed (%s)" % repr(_e)[:160])
    if args.bigwig:
        # Import bigwig_helper only, since predict_to_bigwig imports TensorFlow.
        import chrombpnet.evaluation.make_bigwigs.bigwig_helper as bigwig_helper

        outputlen = int(np.asarray(logits).shape[1])
        regions = bigwig_helper.get_regions(args.regions, outputlen, np.asarray(used, dtype=bool))
        if int(outputlen) != int(_OV.L):
            raise SystemExit(
                f"[pred_bw_fast] ERROR: the metrics need an output length of {_OV.L}, but the model's is {outputlen}."
            )
        _um = np.asarray(used, dtype=bool)
        # Restrict the mask to the regions kept in `_ov_df`.
        if _ov_fits is not None and len(_um) == len(_ov_fits):
            _um = _um[_ov_fits]
        T_m = _OV.finish(np.asarray(logcts, dtype=np.float32), [[r[0], r[-1]] for r in regions], used_mask=_um)
        stamp["metrics_stage"] = "computed while the model runs"
        stamp["metrics_stage_timings_s"] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in T_m.items()}
    stamp["outputs"] = sorted(
        os.path.realpath(f)
        for f in (
            [prefix + ".bw", prefix + "_preds.bed"]
            + ([args.output_prefix_stats] if os.path.isfile(args.output_prefix_stats or "") else [])
            + (
                [
                    prefix + "_predictions.h5",
                    prefix + "_metrics.json",
                    prefix + ".counts_pearsonr.png",
                    prefix + ".profile_jsd.png",
                ]
                if args.bigwig
                else []
            )
        )
        if f and os.path.exists(f)
    )
    if stamp["units_dropped_named"] and not args.bigwig:
        print(
            "[pred_bw_fast] Skipped %d region(s) whose input window is not inside a chromosome."
            % stamp["units_dropped_named"],
            flush=True,
        )
    stamp["host_side"] = {
        "kit_dir": os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "base_kit": _BASE_KIT,
        "png_workers": _png_workers.stamp(),
        "writer": "one separate process, reused for every item",
        "finish_legs": "plots in separate processes; parallel h5 writer for %d or more regions"
        % __import__("chrombpnet_fastkit.h5_fast", fromlist=["H5_FAST_MIN_N"]).H5_FAST_MIN_N,
    }
    stamp["import_witness"] = {
        "tensorflow_loaded": "tensorflow" in sys.modules,
        "torch_loaded": "torch" in sys.modules,
        "modules_with_tensorflow_prefix": sum(1 for m in sys.modules if m.startswith("tensorflow")),
        "forward": _route,
    }
    stamp["featurise_prefetch"] = stamp.get("prefetch")
    stamp["malloc_env"] = _MALLOC_STAMP
    if _MULTI_CTX is not None:
        stamp["multi"] = dict(_MULTI_CTX, resident="the model, kernels and genome are shared by all items")
    _RECORD["items"].append(
        dict(
            stamp,
            item=len(_RECORD["items"]) + 1,
            prefix=(args.output_prefix if _primary else prefix),
            model_suffix=_sfx,
            regions=args.regions,
        )
    )
    _record_path = _write_record()
    # Raise on a missing or empty output before exit_fast ends the process.
    _EXPECTED = (
        [prefix + ".bw", prefix + "_preds.bed"]
        + ([args.output_prefix_stats] if os.path.isfile(args.output_prefix_stats or "") else [])
        + ([prefix + "_predictions.h5", prefix + "_metrics.json"] if args.bigwig else [])
        + [
            f
            for f in ([prefix + ".counts_pearsonr.png", prefix + ".profile_jsd.png"] if args.bigwig else [])
            if os.path.exists(f)
        ]
    )
    _missing = [f for f in _EXPECTED if not (os.path.exists(f) and os.path.getsize(f) > 0)]
    if _missing:
        raise SystemExit("[pred_bw_fast] ERROR: these output files are missing or empty: %s" % _missing)
    return _EXPECTED, _record_path


def _stats_path(path, suffix):
    """Return one model's -os stats path."""
    if (
        not path
        or suffix == _MODELS[-1][1]
        or os.path.islink(path)
        or (os.path.exists(path) and not os.path.isfile(path))
    ):
        return path
    return path + suffix if os.access(os.path.dirname(path) or ".", os.W_OK) else path


def _run_item(_regions, _output_prefix, _stats_file):
    """Run each model on one item, in upstream's order (-cmb, -cm, -bm)."""
    args.regions, args.output_prefix = _regions, _output_prefix
    _primary_sfx = "_chrombpnet" if args.chrombpnet_model else _MODELS[0][1]
    _exp_all = []
    _rp = None
    for _model, _sfx in _MODELS:
        args.output_prefix_stats = _stats_path(_stats_file, _sfx)
        _is_cm = _sfx == "_chrombpnet"
        _exp, _rp = _run_model(
            _model, _sfx, (_FORWARD if _is_cm else _TF_FORWARD), (_ND if _is_cm else _TF_ND), _sfx == _primary_sfx
        )
        _exp_all += _exp
    return _exp_all, _rp


import importlib.util as _ilu

_exit_py = os.path.join(_BASE_KIT, "torch", "chrombpnet_k1", "_exit.py")
_spec = _ilu.spec_from_file_location("_kit_exit", _exit_py)
_kx = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_kx)
if _MULTI_CTX is None:
    _EXPECTED, _STAMP = _run_item(*_ITEMS[0])
    _t_stop = _time_p.time()
    _png_workers.stop()
    _kit_ps.stop_prespawned_writer()
    print("[pred_bw_fast] Finished in %.1f s." % (_t_stop - _T_PROC0), flush=True)
    if _RECORD.get("bare_run"):
        print("[pred_bw_fast] Run details were saved to %s" % _STAMP, flush=True)
    _kx.exit_fast(_STAMP, outputs=_EXPECTED)
# Multi-item loop: the model, kernels and genome stay loaded across items.
import time as _time_m, hashlib as _hl_m

_T_LOAD = _time_m.time() - _T_PROC0
_ALL = []
_failed = 0
_STAMP = None
print("[pred_bw_fast] Ready after %.1f s. Predicting %d regions files." % (_T_LOAD, len(_ITEMS)), flush=True)
for _i, (_rg, _op, _os_) in enumerate(_ITEMS, 1):
    _t_item = _time_m.time()
    _MULTI_CTX["item_index"] = _i
    _MULTI_CTX["load_s"] = round(_T_LOAD, 3)
    try:
        _exp, _STAMP = _run_item(_rg, _op, _os_)
    except kit.UnusableRegions as e:
        print(f"[pred_bw_fast] ERROR: skipping {_op}: {e}", file=sys.stderr, flush=True)
        _failed += 1
        continue
    for _p in _exp + [_STAMP]:  # Fsync the item's outputs before taking its wall time.
        _fd_ = os.open(_p, os.O_RDONLY)
        try:
            os.fsync(_fd_)
        except OSError as e:
            if e.errno not in (errno.EINVAL, errno.ENOSYS, errno.ENOTSUP):
                raise  # Some file systems have no fsync.
        finally:
            os.close(_fd_)
    # Untrack finished outputs so a later item's failure cannot delete them.
    kit._FINAL_OUTPUTS_NEW[:] = [_p for _p in kit._FINAL_OUTPUTS_NEW if _p not in set(_exp)]
    _ALL += _exp
    _wall = _time_m.time() - _t_item
    _sha = {os.path.basename(_p): _hl_m.sha256(open(_p, "rb").read()).hexdigest() for _p in _exp}
    _RECORD["items"][-1].update(wall_s=round(_wall, 3), cold=_i == 1, sha256=_sha)
    _STAMP = _write_record()
    print("[pred_bw_fast] Finished %d/%d (%s) in %.1f s." % (_i, len(_ITEMS), _op, _wall), flush=True)
if _failed:
    sys.exit(f"[pred_bw_fast] ERROR: {_failed} of the {len(_ITEMS)} regions files were skipped (see above).")
print("[pred_bw_fast] Finished %d regions files in %.1f s." % (len(_ITEMS), _time_m.time() - _T_PROC0), flush=True)
_png_workers.stop()
_kit_ps.stop_prespawned_writer()
if _RECORD.get("bare_run"):
    print("[pred_bw_fast] Run details were saved to %s" % _STAMP, flush=True)
_kx.exit_fast(_STAMP, outputs=_ALL)
