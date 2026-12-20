# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Run Chai-1 predictions with the kit when possible, and otherwise with the original code.

The kit's functions replace chai_lab's only during a call, so user code sees, wraps and edits
the originals.
"""

from __future__ import annotations

import _signal as signal  # `signal` itself can call a handler's repr(), which may be slow.
import contextlib
import functools
import os
import re
import shlex
import sys
import threading
import types
from pathlib import Path

from . import changes, forward_timer, letters, pairtrack, pitfalls, postproc, precision, room
from .report import PREFIX, note, warn

COMPONENTS = "feature_embedding bond_loss_input_proj token_embedder trunk diffusion_module confidence_head".split()
# chai_lab names that the kit replaces or runs during a prediction.
WATCHED = (
    r"\.(ranking|cif_utils|pdb_utils|collate|features|feature_factory|model|esm|rdkit|tensor_utils)\.|ResidueTokenizer|[Cc]onformer"
    r"|chai1\.(?!DiffusionConfig|run_|make_all_atom|read_inputs|generate_colabfold|get_\w+_context)"
)
# These run before or after the model, so user code that patches them still gets the kit's model.
FEATURES, RANKING = r"\.(esm|rdkit)\.|ResidueTokenizer|[Cc]onformer|chai1\.load_chains", r"\.ranking\.|chai1\.rank$"
AROUND_THE_MODEL = (
    rf"{FEATURES}|{RANKING}|\.(cif_utils|pdb_utils|collate|features|feature_factory)\."
    r"|chai1\.(save_to_cif|plot_msa|get_scores|get_chain_letter|StructureCandidates|Collate|feature_|raise_if|set_seed)"
)
ONE_AT_A_TIME = threading.RLock()  # Predictions share modules and torch's random generators.
_BUILDING = threading.Lock()
_OWN_THREADS = set()
# Modules that start housekeeping threads.
_SERVICES = "tqdm", "ipykernel", "IPython.core.history", "zmq.utils.garbage", "torch._inductor"


def _stamps(folder, conformers) -> list:
    files = [Path(folder, f"models_v2/{name}.pt") for name in COMPONENTS] + [Path(getattr(conformers, "path", ""))]
    return [
        (file.resolve(), (stat := file.stat()).st_ino, stat.st_size, stat.st_mtime_ns)
        for file in files
        if file.is_file()
    ]


def _unless_weights(download):
    """Wrap chai-lab's downloader to raise on missing Chai-1 weights instead of downloading them."""

    @functools.wraps(download)
    def checked(http_url: str, path) -> None:
        if http_url.startswith("https://chaiassets.com/chai1-inference-") and not path.exists():
            folder = path.absolute().parents[path.suffix == ".pt"]
            raise FileNotFoundError(
                f"{path.absolute()} not found. The kit does not download weights during a run. Set CHAI_DOWNLOADS_DIR "
                "to an absolute path before importing chai_lab, or run: bash run.sh install --weights "
                f"{shlex.quote(str(folder))}"
            )
        download(http_url, path)

    return checked


def _slower(why: str) -> None:
    warn(f"using the original Chai-1 code, which is much slower, because this program {why}")


@contextlib.contextmanager
def _tf32(torch):
    """Enable TF32 inside the block, unless user code has set it."""
    b, before, me = torch.backends, [], threading.current_thread()
    # These backends inherit torch.backends.fp32_precision when their own setting is "none".
    newer = (b.cuda.matmul, b.mkldnn.matmul) if hasattr(b, "fp32_precision") else ()
    alone = all(
        t is me
        or t in _OWN_THREADS
        or t.name.startswith("chai1_tailasync")
        or str(getattr(getattr(t, "_target", None) or t, "__module__", "")).startswith(_SERVICES)
        for t in threading.enumerate()
    )
    if not precision.probe("tf32", torch):
        if newer and b.cuda.matmul.fp32_precision == "ieee":
            note("predictions will be slower because this program has disabled TF32")
        else:
            before = [(b.cuda.matmul, "allow_tf32", False)]
            before += [
                (m, "fp32_precision", "none" if m.fp32_precision == b.fp32_precision else m.fp32_precision)
                for m in newer
            ]
            b.cuda.matmul.allow_tf32 = True
            if not alone:
                pitfalls.warn(
                    "during predictions, TF32 is also enabled for this program's other threads, making their float32 "
                    "GPU matmuls less precise. To avoid this, set MODEL_OPT_LEVERS_OFF=tf32"
                )
    try:
        yield
    finally:
        for setting in before:
            setattr(*setting)
        if alone:
            _OWN_THREADS.update(set(threading.enumerate()) - {me})


def _time_limit_handlers() -> dict:
    """Return the script's handlers for common time-limit signals. Only the main thread runs them."""
    if threading.current_thread() is not threading.main_thread():
        return {}
    numbers = signal.SIGALRM, signal.SIGUSR1, signal.SIGUSR2, signal.SIGXCPU
    return {number: handler for number in numbers if callable(handler := signal.getsignal(number))}


def _uninterrupted(function, /, *args, **named):
    """Hold a signal handler's error until `function` ends, so it isn't mistaken for a failed optimization."""
    handlers, errors, pid = _time_limit_handlers(), [], os.getpid()

    def hold(number, frame):
        try:
            handlers[number](number, frame)
        except Exception as error:
            if pid != os.getpid():  # The call has ended, or this is a forked child.
                raise
            errors[:] = [error]

    try:
        for number in handlers:
            signal.signal(number, hold)
        result = function(*args, **named)
    except Exception:
        if not errors:
            raise
    finally:
        pid = None
        for number, handler in handlers.items():
            if signal.getsignal(number) is hold:
                signal.signal(number, handler)
    if errors:
        raise errors.pop()
    return result


def install(torch, chai1, esm, load_kit, tf32: bool) -> None:
    """Wrap chai-lab's entry points and load the kit on first use.

    Loading is deferred because it initializes CUDA.
    """
    from opt_core import gates

    from . import stack

    build, fold, stock_loader = chai1.make_all_atom_feature_context, chai1.run_folding_on_context, chai1.load_exported
    paths, kit, failed, lent = sys.modules["chai_lab.utils.paths"], {}, False, set()
    first_files = _stamps(os.environ["CHAI_DOWNLOADS_DIR"], paths.cached_conformers)
    numerics = functools.partial(_tf32, torch) if tf32 else contextlib.nullcontext

    def fold_and_wait(*args, **settings):
        try:
            return fold(*args, **settings)
        finally:
            if writer := postproc._STATE["tail"]:
                writer.join()

    forward_timer.install(timed := types.SimpleNamespace(run_folding_on_context=fold_and_wait), PREFIX)

    def changed(pattern: str) -> list:
        was_lent = set(lent)  # Snapshot, since another thread may remove names from `lent` during the scan.
        return [name for name in changes.among(pattern) if name not in was_lent | lent]

    def why_not(device) -> str | None:
        if failed:
            return (
                f"could not load the kit ({stack.status().get('reason') or 'it was interrupted'}). The original code "
                "may also need more GPU memory"
            )
        if names := [name for name in changed(WATCHED) if not re.search(AROUND_THE_MODEL, name)]:
            return f"has changed {names[0]}"
        if names := changes.patched_in_torch():
            return f"has changed {names[0]}"
        if any(map(changes.foreign, (build, fold, stock_loader, torch.jit.load))) or hasattr(
            stock_loader, "cache_info"
        ):
            return "has replaced torch.jit.load, or one of chai-lab's functions before the kit was enabled"
        if any(
            _stamps(folder, paths.cached_conformers) != first_files
            for folder in (paths.downloads_path, os.environ.get("CHAI_DOWNLOADS_DIR", ""))
        ):
            return f"has changed the Chai-1 files or their directory. The weights in {paths.downloads_path} are used"
        if pairtrack.miscomputed():
            return "ran a GPU kernel that failed a self-check. Earlier predictions may be wrong"
        if str(device) == "cpu":
            return "predicts on the CPU"
        if device and (str(device) not in ("cuda", "cuda:0") or torch.cuda.current_device()):
            return "uses a device other than cuda:0. Select the GPU with CUDA_VISIBLE_DEVICES instead"
        if gates.torch_mode() or torch.is_autocast_enabled() or torch.get_default_dtype() != torch.float32:
            return "uses a TorchFunctionMode, a TorchDispatchMode, autocast or another default dtype"
        return "has its own CUDA allocator" if torch.cuda.get_allocator_backend() == "pluggable" else None

    def load() -> None:
        nonlocal failed
        before = {module: dict(vars(module)) for module in (chai1, esm)}
        try:
            # Restore the originals so the kit doesn't keep patches that user code later undoes.
            vars(chai1).update(originals)
            # Preserve the CPU RNG state, since loading draws random numbers.
            with numerics(), torch.random.fork_rng(devices=[]):
                gates.guard_captures()
                if load_kit():
                    kit.update({module: dict(vars(module)) for module in before})
        finally:
            failed = not kit  # A failed load can't be retried.
            for module, names in before.items():
                vars(module).update(names)

    @contextlib.contextmanager
    def lending(*places):
        # The kit's modules can't run in inference mode.
        with contextlib.ExitStack() as undo, torch.inference_mode(False), torch.no_grad():
            if not kit:
                with gates.wait_for(ONE_AT_A_TIME):
                    kit or failed or _uninterrupted(load)
            for module, name in places if kit else ():
                lent.add(dotted := f"{module.__name__}.{name}")
                undo.callback(lent.discard, dotted), undo.callback(setattr, module, name, getattr(module, name))
                setattr(module, name, kit[module][name])
            yield

    @functools.wraps(build)
    def make_features(*args, **settings):
        device = str(settings.get("esm_device") or "cpu")
        # A CPU call may use an already-loaded kit but must not load it and initialize CUDA.
        if kit and device == "cpu":
            device = None
        # Off the main thread, load the kit only from run_inference, since the main thread may still
        # be patching chai-lab.
        ready = (
            kit
            or threading.current_thread() is threading.main_thread()
            or sys._getframe(1).f_code.co_name == "run_inference"
        )
        with contextlib.ExitStack() as around:
            if changed(FEATURES):
                # Wait for any kit load, which temporarily hides these changes from every thread.
                kit or around.enter_context(gates.wait_for(ONE_AT_A_TIME))
            elif ready and not why_not(device) and _BUILDING.acquire(blocking=False):
                around.callback(_BUILDING.release)
                around.enter_context(lending((chai1, "load_chains_from_raw"), (esm, "esm_model")))
            letters.warn(context := build(*args, **settings))
        return context

    def load_wrapped(comp_key, device):
        module = _uninterrupted(kit[chai1]["load_exported"], comp_key, device)

        def forward(*inputs, **named):
            with numerics():
                return _uninterrupted(module.forward, *inputs, **named)

        return types.SimpleNamespace(forward=forward)

    def kit_fold(*args, **settings):
        with lending():  # Loads the kit on first use.
            pass
        if not kit:
            _slower(why_not(None))
            return fold(*args, **settings)
        places = [(chai1, "load_exported"), (chai1, "center_random_augmentation")]
        if changed(WATCHED):  # Patched functions may run, so limit TF32 to the model and skip the writer thread.
            with lending(*places, *([] if changed(RANKING) else [(chai1, "rank")])):
                chai1.load_exported = load_wrapped
                return timed.run_folding_on_context(*args, **settings)
        # The writer thread stops when the main thread exits. With a display, matplotlib may use Tk,
        # which crashes off the main thread.
        if threading.current_thread() is threading.main_thread() and not (
            os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
        ):
            places += [(chai1, "save_to_cif"), (chai1, "plot_msa")]
        with lending(*places, (chai1, "rank")), numerics():
            if _time_limit_handlers():
                chai1.load_exported = load_wrapped
            return timed.run_folding_on_context(*args, **settings)

    @functools.wraps(fold)
    def predict(*args, **settings):
        with gates.wait_for(ONE_AT_A_TIME):
            if why := why_not(settings.get("device") or "cuda:0"):
                _slower(why)
                return fold(*args, **settings)
            result = room.with_room(kit_fold, fold, esm)(*args, **settings)
            if pairtrack.miscomputed():
                raise RuntimeError(
                    f"a GPU kernel failed a comparison with the original code ({pairtrack.verdict()}), so this and "
                    "earlier predictions may be wrong. Rerun them with mode off, in a new output directory."
                )
            if kit:
                stack.warn_of_losses(stack.status()["mode"])
            return result

    @functools.wraps(stock_loader)
    def load_exported(*args, **settings):
        if not ONE_AT_A_TIME._is_owned():
            _slower("loads the model's parts itself, or imported run_folding_on_context before the kit was enabled")
        return stock_loader(*args, **settings)

    for module in paths, esm:
        module.download_if_not_exists = _unless_weights(module.download_if_not_exists)
    chai1.make_all_atom_feature_context, chai1.run_folding_on_context, chai1.load_exported = (
        make_features,
        predict,
        load_exported,
    )
    originals = {
        name: getattr(chai1, name)
        for name in ("load_chains_from_raw", "save_to_cif", "plot_msa", "StructureCandidates")
    }
    changes.watch(chai1)
