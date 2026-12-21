# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Restart a run with safer settings if the kit's kernels or CUDA graphs fail, or GPU memory runs out.

The new process takes over the old one's MSAs, templates and finished predictions.
"""

import atexit
import contextlib
import functools
import glob
import os
import pickle
import re
import shutil
import signal
import sys
import tempfile
import traceback

from . import modes, report

GRAPHS = ("cuda_graphs", "trunk_graph")
# `rollout_bf16` is listed so that a restart doesn't run the original layers at lower precision.
KERNELS = (
    *("trimul_v4", "triatt_block", "pair_transition", "trimul_exact", "trimul_cueq", "triatt_exact"),
    *("transition_exact", "exactln", "ln_provider", "templ_embed", "apb_trunk"),
    *("dit_attn", "dit_glue", "token_agg", "atom_window", "rollout_bf16"),
)
CACHES = ("paircache", "castcache", "atom_hoist", "apb_hoist")
KERNEL_FILES = r"/opt_core/(kernels/|attn/|of3_sampler/|of3_trunk/templ_embed|trimul)|_opt/(cells/|of3_tr|of3_exactln)"
# OpenFold3's writer makes its summary from these.
COUNTS = "total_count", "success_count", "failed_count", "failed_queries"
ENV_HANDED = "MODEL_OPT_RESTART_FD"
HANDED = {}  # What the process before a restart handed over.
DUE = None  # The files that this run must write.
_RETRIES = {}  # By batch, the queries to retry at the end, and their kernel's error, or None if memory ran out.
_ENVIRON = dict(os.environ)  # Copied before a mode sets its own variables.
if ENV_HANDED in os.environ:
    with open(int(os.environ.pop(ENV_HANDED)), "rb") as _file:
        HANDED.update(pickle.load(_file))


def _in_a_capture(error) -> bool:
    while error is not None:
        for frame, _ in traceback.walk_tb(error.__traceback__):
            file = os.path.basename(frame.f_code.co_filename)
            if file == "of3_graphs.py" and frame.f_code.co_name == "_capture":
                return True
            if file == "trunk_graph.py" and "graph" in frame.f_locals and "static_out" not in frame.f_locals:
                return True
        error = error.__context__
    return False


def _from_a_kernel(error: Exception) -> bool:
    from opt_core.oom import is_oom

    from . import status

    if is_oom(error):
        return False
    model = ("openfold3.", "of3_offload")
    if status().get("mode") == "exact":  # A restart would make the same cuEquivariance call, so it can't help.
        model += ("cuequivariance",)
    kernel = False  # The error belongs to whichever ran last, a kernel's code or the model's.
    for frame, _ in traceback.walk_tb(error.__traceback__):
        if frame.f_globals.get("__name__", "").startswith(model):
            kernel = False
        elif re.search(KERNEL_FILES, frame.f_code.co_filename):
            kernel = True
    return kernel


def _trainer():
    # Check the name first, since reading other frames' f_locals would keep an error and its GPU tensors alive.
    frames = (frame for frame, _ in traceback.walk_stack(sys._getframe(1)))
    return next((x.f_locals["trainer"] for x in frames if x.f_code.co_name == "_call_and_handle_interrupt"), None)


def _inputs() -> dict:
    """Return when each file on the command line last changed, or None for a pipe."""
    paths = {part for word in sys.orig_argv for part in (word, word.partition("=")[2])}
    files = [path for path in paths if os.path.exists(path) and not os.path.isdir(path)]
    return {path: os.stat(path).st_mtime_ns if os.path.isfile(path) else None for path in files}


_FIRST_INPUTS = _inputs()


def _inputs_changed() -> bool:
    changed = dict(_FIRST_INPUTS.items() - _inputs().items())
    # OpenFold3 rewrites inference_query_set.json, which may be the input, so accept a file with this run's queries.
    with contextlib.suppress(AttributeError, OSError, ValueError):
        queries = _trainer().datamodule.inference_config.query_set
        return any(not path.endswith(".json") or queries.from_json(path) != queries for path in changed)
    return bool(changed)


def _can_restart() -> bool:
    """Return False for a user's own program, for one of several processes, and if the inputs can't be read again."""
    from opt_core.of3_scripts import in_a_script

    from . import status

    distributed = sys.modules.get("torch.distributed")
    return not (
        in_a_script()
        or status().get("inherited")
        or "LOCAL_RANK" in os.environ
        or (distributed and distributed.is_initialized())
        or None in _FIRST_INPUTS.values()
        or _inputs_changed()
    )


def _cancelled() -> bool:
    return bool((trainer := _trainer()) and trainer.received_sigterm)  # Lightning keeps running after SIGTERM.


def _on(names) -> list:
    from . import status

    # Skip optimizations already off, so restarts can't loop.
    return [name for name in status()["levers"] if name in names and name not in modes.levers_off_names(_ENVIRON)]


def without(names: list, environ) -> dict:
    """Return a copy of `environ` that turns off the optimizations in `names`."""
    # Remove their variables too, since the mode would reject them.
    taken = [other for name in names for other in modes.LEVERS_OFF_TAKES.get(name, ())]
    unset = {key for name in names + taken for key in modes.LEVER_SWITCHES.get(name, ())}
    unset.update(modes.PAIR_ENVS if {"trimul_v4", "triatt_block", "pair_transition"} & {*names} else ())
    off = ",".join([*modes.levers_off_names(environ), *names])
    return {key: value for key, value in environ.items() if key not in unset} | {modes.ENV_LEVERS_OFF: off}


def check(error: Exception, queries=None) -> None:
    """Restart if one of the kit's kernels or CUDA graphs caused `error`."""
    from opt_core import lost

    from . import status
    from .stack import failed_graphs

    # A signal can cause an error at any line.
    if "DataLoader worker" in str(error) or _cancelled() or lost.from_a_signal(error):
        return
    if failed_graphs() or _in_a_capture(error):
        _restart_without(GRAPHS, str(error).partition("\n")[0])
    elif _from_a_kernel(error):
        # `queries` is None in the chunk tuner, where going on would change exact mode's results.
        if not _others_may_work() or queries is None and status()["mode"] == "exact":
            _restart_without(GRAPHS + KERNELS, error)
        elif queries:
            _retry_at_the_end(queries, f"{type(error).__name__}: {error}")


def check_early(error: Exception) -> None:
    """If `error` calls for a restart right away, do that before OpenFold3 logs the query as failed."""
    with contextlib.suppress(Exception):  # If the restart fails, the later check tries again and ends the run.
        if _can_restart():
            check(error, queries=[])


def _gpu_works() -> bool:
    with contextlib.suppress(RuntimeError):
        sys.modules["torch"].cuda.synchronize()
        return True
    return False


def _others_may_work() -> bool:
    """Return whether a prediction has succeeded, and the GPU still works."""
    with contextlib.suppress(RuntimeError):
        if _can_restart() and (trainer := _trainer()) and _writer(trainer).total_count > _writer(trainer).failed_count:
            return _gpu_works()
    return False


def _retry_at_the_end(queries: list, cause=None) -> None:
    """Retry `queries` after the other predictions, so that those keep their optimizations."""
    from pytorch_lightning.callbacks import LambdaCallback

    def retry(failures):
        if _cancelled():
            return
        if causes := [cause for _, cause in failures if cause]:
            _restart_without(GRAPHS + KERNELS, causes[0])
        if short := [query for queries, cause in failures if not cause for query in queries]:
            _save_memory(short)

    if not _can_restart():
        return retry([(queries, cause)])
    if not _RETRIES:
        _trainer().callbacks.append(LambdaCallback(on_predict_end=lambda *_: retry(_RETRIES.values())))
    _RETRIES[_reached(_trainer())] = queries, cause


def _save_memory(queries: list) -> None:
    from . import status

    cause = f"{', '.join(dict.fromkeys(queries))} ran out of GPU memory"
    first = _RETRIES and "short_of_memory" not in HANDED
    if first:
        HANDED["short_of_memory"] = True
    if status()["mode"] != "big":
        _restart_without(GRAPHS + KERNELS + CACHES, cause)
    elif "of3_offload" not in sys.modules:
        off = [name for name in modes.levers_off_names(_ENVIRON) if name in modes.LINES["big", "resident"].levers]
        environ = _ENVIRON | {modes.OF3O_GATE_ENV: "none", modes.ENV_LEVERS_OFF: ",".join(off)}
        _restart(f"{cause}. Trying again with big mode's offloading.", environ)
    elif first and _trainer().precision == "32-true":  # As in run_openfold by default.
        _restart(f"{cause}. Trying again in bfloat16, unless your runner yaml sets a precision.", _ENVIRON)
    elif HANDED and _ENVIRON.get(modes.OF3O_GATE_ENV) == "none":  # A small query that offloading didn't help enough.
        _restart_without(KERNELS + CACHES, cause)


def _reached(trainer) -> int:
    return trainer.predict_loop.batch_progress.current.completed


def _restart_without(names, cause) -> None:
    if names := _on(names):
        message = "Making the remaining predictions without them."
        _restart(message, without(names, _ENVIRON), dict.fromkeys(names, cause))


def _restart(message: str, environ: dict, causes=()) -> None:
    """Replace this process with one that has `environ`, or else tell the user what to set."""
    from opt_core import lost

    from . import own_folders, status, templ_census

    if not _can_restart():
        if settings := " ".join(f"{key}={value}" for key, value in environ.items() if _ENVIRON.get(key, "") != value):
            _warn(f"this run can't restart itself with safer settings. To try them, run it again with {settings}")
        return
    lost.go_on(report.PREFIX, status()["mode"], causes)
    _warn(message)
    atexit._run_exitfuncs()  # exec skips exit handlers, which finish writing predictions and stop workers.
    if trainer := _trainer():
        data, writer = trainer.datamodule, _writer(trainer)
        loaded = HANDED.pop("loaded", range(trainer.num_predict_batches[0]))
        left = [index for at, index in enumerate(loaded) if at >= _reached(trainer) or at in _RETRIES]
        for queries, _ in _RETRIES.values():  # These get another try, so they haven't failed yet.
            writer.total_count, writer.failed_count = writer.total_count - 1, writer.failed_count - 1
            for query in queries:
                writer.failed_queries.remove(query)
        HANDED.update(
            due=DUE,
            left=sorted({*left} & {*HANDED.get("left", left)}),
            counts={name: getattr(writer, name) for name in COUNTS},
            templates=templ_census._FEATURISED,
            declared=templ_census._LAST,
            folders={name: vars(own_folders)[name] for name in own_folders.RECORDS},
            # Pickled separately, since unpickling imports OpenFold3, which must wait until the mode is on.
            prepared=pickle.dumps([data.inference_config.query_set, *(x.__getstate__() for x in _settings(data))]),
        )
    # PyTorch's batches are open files in /dev/shm. Close them at exec, or the new process could hang for lack of room.
    for link in glob.glob("/proc/self/fd/*"):
        with contextlib.suppress(OSError):
            if "/shm/torch_" in os.readlink(link):
                os.set_inheritable(int(os.path.basename(link)), False)
    with tempfile.TemporaryFile() as file:
        pickle.dump(HANDED, file)
        file.seek(0)
        os.set_inheritable(file.fileno(), True)
        sys.stdout.flush()
        sys.stderr.flush()
        os.execve(sys.executable, [sys.executable, *sys.orig_argv[1:]], environ | {ENV_HANDED: str(file.fileno())})


def _writer(trainer):
    return next(x for x in trainer.callbacks if hasattr(x, "failed_queries"))


def _settings(data) -> tuple:
    return data.msa_computation_settings, data.inference_config.template_preprocessor_settings


def _resume(data) -> None:
    """Stand in for the MSA and template search, and skip the predictions that were already made."""
    from openfold3.core.data.framework.single_datasets.inference import InferenceDataset
    from pytorch_lightning.callbacks import LambdaCallback

    from . import own_folders, status, templ_census

    def only_those_left(dataset):
        list_all(dataset)
        dataset.datapoint_cache = dataset.datapoint_cache.iloc[HANDED["left"]]

    def skip_if_made(trainer, module, batch, index, *_, **__):
        if index not in HANDED["left"]:
            batch["repeated_sample"] = True

    data.inference_config.query_set, *states = pickle.loads(HANDED["prepared"])
    for settings, state in zip(_settings(data), states):
        settings.__setstate__(state)
    for folder in own_folders._MADE:  # This process uses the old one's folders instead.
        shutil.rmtree(folder, ignore_errors=True)
    vars(own_folders).update(HANDED["folders"])
    vars(_writer(data.trainer)).update(HANDED["counts"])
    templ_census._FEATURISED.update(HANDED["templates"])
    templ_census._LAST = HANDED["declared"]
    if status()["mode"] == "exact":  # Load all inputs, to draw mode `off`'s random numbers.
        data.trainer.callbacks.insert(0, LambdaCallback(on_predict_batch_start=skip_if_made))
    else:
        list_all, InferenceDataset.create_datapoint_cache = InferenceDataset.create_datapoint_cache, only_those_left
        HANDED["loaded"] = HANDED["left"]


def _checking(log):
    @functools.wraps(log)
    def call(module, error, query_id):
        from opt_core.oom import is_oom

        log(module, error, query_id)
        check(error, query_id)
        if is_oom(error):
            _retry_at_the_end(query_id)

    return call


def _stopping(batch_end):
    """Stop a one-GPU command between predictions after SIGTERM, since Lightning would go on and can hang."""
    from opt_core.of3_scripts import in_a_script

    @functools.wraps(batch_end)
    def call(module, *args, **keywords):
        batch_end(module, *args, **keywords)
        if _cancelled() and not in_a_script() and (trainer := module.trainer).world_size == 1:
            if _reached(trainer) + 1 < trainer.num_predict_batches[0]:
                raise SystemExit(128 + signal.SIGTERM)

    return call


def _telling(tune):
    """Wrap OpenFold3's chunk tuner, which takes any RuntimeError for a lack of memory and picks smaller chunks."""
    from . import status

    @functools.wraps(tune)
    def call(tuner, representative_fn, *args, **keywords):
        def trial(*args, **keywords):
            try:
                return representative_fn(*args, **keywords)
            except RuntimeError as error:
                if _from_a_kernel(error):
                    # Restart if smaller chunks would make `exact` differ from `off`, or can't help.
                    if status()["mode"] == "exact" or not _gpu_works():
                        check(error)
                    cause = str(error).partition("\n")[0]
                    _warn(f"a kernel failed ({cause}), so OpenFold3 picks smaller chunks. Results may differ slightly.")
                raise

        return tune(tuner, trial, *args, **keywords)

    return call


@functools.cache
def _warn(message: str) -> None:
    print(f"\n{report.PREFIX} WARNING: {message}", file=sys.stderr)


def install() -> None:
    from opt_core import autoload

    if "OF3TP_RANK" in os.environ:  # The multi-GPU launcher restarts its ranks itself.
        return
    patch = functools.partial(autoload.patch_attr_at_import, tag=report.TAG, name="restart")
    patch("openfold3.projects.of3_all_atom.runner", "OpenFold3AllAtom._log_predict_exception", _checking)
    patch("openfold3.projects.of3_all_atom.runner", "OpenFold3AllAtom.on_predict_batch_end", _stopping)
    patch("openfold3.core.utils.chunk_utils", "ChunkSizeTuner.tune_chunk_size", _telling)
    if "prepared" in HANDED:
        patch("openfold3.core.data.framework.data_module", "InferenceDataModule.prepare_data", lambda _: _resume)
