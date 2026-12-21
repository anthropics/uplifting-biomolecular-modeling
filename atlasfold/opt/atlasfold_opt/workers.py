"""Enable the parent's mode in AtlasFold's spawned `--gpu-ids` workers, which start without it."""

import functools
import os
import sys

SITE = "atlasfold.cli.multigpu"
ATTR = "worker_entry"


def _inputs_of(args) -> dict:
    try:
        from . import inputs_hint

        p = getattr(args, "input_fasta", None)
        return inputs_hint.from_argv(["--input-fasta", str(p)]) if p else {}
    except Exception:  # noqa: BLE001
        return {}


def worker_entry(
    worker_index,
    args,
    assignments,
    gpu_ids,
    model_type,
    *,
    mode: str,
    det: int = 0,
    allow_partial: bool = False,
    to_parent=None,
):
    """Run upstream's worker entry point with `mode` enabled, and report any failed check."""
    from . import TAG, enable

    gpu = gpu_ids[worker_index]
    enable(mode, det=det, n_gpu=1, allow_partial=allow_partial, trigger=f"worker:gpu{gpu}", inputs=_inputs_of(args))
    from . import phase_timing
    from .hooks import output_overlap

    phase_timing.install()
    # Start the output writer here, since the import hook runs too early.
    if writer := output_overlap._WORKER:
        if writer.dead:  # The import hook's attempt came too early, so reset its status.
            writer.ledger.set("worker_dead", "none"), writer.ledger.set("worker_start", "later")
        if model_type == "multimer":
            output_overlap.start_worker(writer.ledger)
    import importlib

    mg = importlib.import_module(SITE)
    stock = getattr(getattr(mg, ATTR), "__wrapped_stock__", None) or getattr(mg, ATTR)
    try:
        stock(worker_index, args, assignments, gpu_ids, model_type)
    finally:
        from .stack import doubtful, gates_verdict

        v = gates_verdict()
        word = "ok" if v["ok"] else "refused:" + ";".join(f"{l}:{r}" for l, r in v["refused"])
        sys.stderr.write(f"[{TAG}] WORKER gpu={gpu} pid={os.getpid()} mode={mode} det={det} gates={word}\n")
        sys.stderr.flush()
        if not v["ok"]:
            if to_parent is None:
                sys.exit(3)
            # Exiting would make torch kill the other workers.
            # Keep this message small, since the parent reads the pipe only after all workers end.
            to_parent.send(
                [(lever, str(why)[:150]) for lever, why in sorted(v["refused"], key=lambda r: not doubtful(r[1]))[:12]]
            )


@functools.cache
def _pipe() -> tuple:
    import multiprocessing

    return multiprocessing.Pipe(duplex=False)


def refused():
    """Yield checks that failed in the workers."""
    while _pipe()[0].poll():
        yield from _pipe()[0].recv()


def install(mode: str, det: int = 0, allow_partial: bool = False) -> dict:
    """Patch `multigpu.worker_entry` so spawned workers enable `mode`."""
    import importlib

    try:
        mg = importlib.import_module(SITE)
        stock = getattr(mg, ATTR)
    except Exception as e:  # noqa: BLE001
        return {"installed": False, "reason": f"{type(e).__name__}:{str(e)[:60]}"}
    if getattr(stock, "__wrapped_stock__", None) is not None:
        return {"installed": True, "reason": "already"}
    wrapped = functools.partial(
        worker_entry, mode=mode, det=int(det or 0), allow_partial=bool(allow_partial), to_parent=_pipe()[1]
    )
    wrapped.__wrapped_stock__ = stock
    wrapped.__qualname__ = f"{ATTR}[atlasfold_opt:workers]"
    setattr(mg, ATTR, wrapped)
    return {"installed": True, "reason": None}


def gpu_ids_of(stock_argv) -> list:
    out, take = [], False
    for w in stock_argv:
        if w == "--gpu-ids":
            take = True
            continue
        if take:
            if w.startswith("-"):
                break
            out.append(w)
    return out
