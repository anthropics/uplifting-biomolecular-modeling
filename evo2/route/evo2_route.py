"""Score the sequences of a FASTA file with Evo 2, writing scores.jsonl in input order.

Each score is the mean per-token log-likelihood of its sequence. Modes `exact` and `fast` need
EVO2_OPT set to the mode, and `off` needs it unset or set to `off`.

    python route/evo2_route.py --model_name evo2_7b --input windows.fa --out_dir out/ [--mode exact|fast|off] [--batch_size N] [--local_path CKPT]
"""

import argparse
import contextlib
import itertools
import json
import math
import os
import struct
import sys

PREFIX = "[evo2-route]"
STOCK_PREFIX = "[evo2-route stock]"
MODES = ("exact", "fast", "off")
KIT_MODES = ("exact", "fast")
KIT_ENV = "EVO2_OPT"
WEIGHTS_ENV = "EVO2_OPT_WEIGHTS"
KERNELS_OFF = {
    "evo2_40b": "use_kernels is off, because it gives NaN scores when the model is split across GPUs",
    "evo2_40b_base": "use_kernels is off, because it gives NaN scores when the model is split across GPUs",
}


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def read_fasta(path):
    """Return [(id, sequence)] in file order, with sequences uppercased."""
    recs, cur, buf = [], None, []
    with open(path, encoding="utf-8-sig") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur is not None:
                    recs.append((cur, "".join(buf).upper()))
                cur, buf = (line[1:].split() or [""])[0], []
            else:
                buf.extend(line.split())
    if cur is not None:
        recs.append((cur, "".join(buf).upper()))
    return recs


def checked(recs):
    """Convert RNA sequences to DNA and warn about non-ACGT characters."""

    def tell(word, which, what):
        if ids := [rid for rid, seq in recs if which(seq)]:
            log(f"{PREFIX} {word}: In {len(ids)} of the records (the first is {ids[0]!r}), {what}")

    def is_rna(seq):
        # Treat a sequence as RNA only if every character is a nucleotide code, so protein sequences are not converted.
        return "U" in seq and set(seq) <= set("ACGTUNRYKMSWBDHV-.")

    tell(
        "NOTE",
        is_rna,
        "U is read as T, since evo2_7b gives U almost no probability. For weights that were trained on U, call "
        "score_sequences yourself.",
    )
    recs = [(rid, seq.replace("U", "T") if is_rna(seq) else seq) for rid, seq in recs]
    if others := {letter for _, seq in recs for letter in set(seq)} - set("ACGT"):
        tell(
            "WARNING",
            others.intersection,
            f"there are letters other than A, C, G and T ({''.join(sorted(others))!a:.60}). They are scored as "
            "written, which can greatly change a score.",
        )
    return recs


def score(model, seqs, batch_size):
    """Return mean log-likelihoods as `score_sequences` does, but excluding padding."""
    if batch_size < 1 or len(set(map(len, seqs))) <= 1:
        return model.score_sequences(seqs, batch_size=batch_size)
    starts = [*range(0, len(seqs), batch_size)]
    largest = max(starts, key=lambda at: len(batch := seqs[at : at + batch_size]) * max(map(len, batch)))
    starts.sort(key=lambda at: at < largest)  # Run the largest batch first, so no work is lost if it does not fit.
    if batch_size == 1:
        return [
            value for _, value in sorted(zip(starts, model.score_sequences([seqs[at] for at in starts], batch_size=1)))
        ]
    import torch
    from evo2.scoring import logits_to_logprobs, prepare_batch, tqdm

    log(
        f"{PREFIX} NOTE: The sequences differ in length, so this command computes the mean scores itself to exclude "
        "padding. Any changes you made to evo2's score_sequences will have no effect."
    )
    scores = [None] * len(seqs)
    for at in tqdm(starts):
        ids, _ = prepare_batch(seqs[at : at + batch_size], model.tokenizer)
        with torch.inference_mode():
            rows = logits_to_logprobs(model.model(ids)[0], ids).float().cpu().numpy()
        scores[at : at + batch_size] = [
            row[: length - 1].mean() for row, length in zip(rows, (ids != model.tokenizer.pad_id).sum(1).tolist())
        ]
    return scores


def set_aside(out_dir):
    if not (names := [name for name in ("scores.jsonl", "run.json") if os.path.lexists(os.path.join(out_dir, name))]):
        return
    for n in itertools.count(1):
        with contextlib.suppress(FileExistsError):
            os.mkdir(aside := os.path.join(out_dir, f"earlier-{n}"))
            break
    for name in names:
        with contextlib.suppress(FileNotFoundError):
            os.rename(os.path.join(out_dir, name), os.path.join(aside, name))
    log(f"{PREFIX} NOTE: Moved the previous results in {out_dir} to {aside}.")


def new_scores_file(out_dir):
    while True:  # Retry if another run in the same folder creates the file first.
        set_aside(out_dir)
        with contextlib.suppress(FileExistsError):
            return open(os.path.join(out_dir, "scores.jsonl"), "x", encoding="utf-8")


def visible_gpus():
    try:
        import torch
    except ImportError:
        return 0
    return torch.cuda.device_count()


def construction(mode, model_name, gpus=1):
    # `use_kernels=True` gives NaN on a model split across GPUs.
    if model_name in KERNELS_OFF or gpus > 1:
        return {}
    return {"use_kernels": True}


def env_clean_line():
    """Return (log_line, None) if no kit code is active in this process, else (None, reason)."""
    engaged = [m for m in ("evo2_opt.activation", "evo2_opt.kit", "evo2_opt.gen") if m in sys.modules]
    import evo2.models as em

    wrapped = hasattr(em.Evo2.__init__, "__wrapped__")
    if os.environ.get(KIT_ENV) not in (None, "", "off") or engaged or wrapped:
        return (
            None,
            f"{KIT_ENV}={os.environ.get(KIT_ENV)!r} kit modules imported={engaged} Evo2.__init__ wrapped={wrapped}",
        )
    return f"{STOCK_PREFIX} ENV-CLEAN ok: {KIT_ENV} unset, no kit module imported, Evo2.__init__ is upstream's", None


def main(argv=None):
    ap = argparse.ArgumentParser(prog="evo2_route.py", description="Score the sequences in a FASTA file with Evo 2.")
    ap.add_argument("--model_name", default="evo2_7b")
    ap.add_argument("--mode", default="exact", choices=MODES)
    ap.add_argument("--input", required=True, help="FASTA file")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--batch_size", type=int, default=1, help="number of sequences per batch (default: 1)")
    ap.add_argument(
        "--local_path",
        default=None,
        help=(
            "checkpoint path (default: $EVO2_OPT_WEIGHTS/<model_name>.pt if present, otherwise "
            "downloaded from Hugging Face)"
        ),
    )
    a = ap.parse_args(argv)
    env_mode = os.environ.get(KIT_ENV)
    if a.mode in KIT_MODES and env_mode != a.mode:
        log(
            f"{PREFIX} ERROR: --mode {a.mode} requires {KIT_ENV}={a.mode}, but got {KIT_ENV}={env_mode!r}. Set "
            "it, or use: bash run.sh score"
        )
        return 2
    if a.mode not in KIT_MODES and env_mode not in (None, "", "off"):
        log(
            f"{PREFIX} ERROR: --mode {a.mode} runs the original Evo 2, but got {KIT_ENV}={env_mode!r}. Unset {KIT_ENV}."
        )
        return 2
    local_path = a.local_path
    if local_path is None and os.environ.get(WEIGHTS_ENV):
        cand = os.path.join(os.environ[WEIGHTS_ENV], f"{a.model_name}.pt")
        local_path = cand if os.path.isfile(cand) else None
    if local_path and os.path.isfile(marker := local_path + ".unverified") and not os.path.getsize(marker):
        log(f"{PREFIX} WARNING: These weights failed the installer's check. If they are your own, delete {marker}.")
    os.makedirs(a.out_dir, exist_ok=True)
    set_aside(a.out_dir)
    recs = checked(read_fasta(a.input))
    if not recs:
        log(f"{PREFIX} ERROR: No FASTA records found in {a.input}")
        return 2
    kw = construction(a.mode, a.model_name, visible_gpus())
    why = (
        ""
        if kw
        else (
            " ("
            f"{KERNELS_OFF.get(a.model_name, 'use_kernels is off, because it requires a single GPU and several are visible')})"
        )
    )
    log(
        f"{PREFIX} START mode={a.mode} model={a.model_name} "
        f"construction=Evo2({a.model_name!r}{''.join(f', {k}={v}' for k, v in kw.items())}){why} n={len(recs)} "
        f"batch_size={a.batch_size} local_path={local_path or '(Hugging Face)'}"
    )
    from evo2 import Evo2

    if a.mode in KIT_MODES and "evo2_opt.activation" not in sys.modules:
        log(f"[evo2-opt] NOT ACTIVE: evo2_opt is not installed for {sys.executable}. Run: bash run.sh install")
        return 3
    if a.mode in KIT_MODES:
        sys.modules["evo2_opt.activation"].SCORING_ONLY = True
    try:
        model = Evo2(a.model_name, local_path=local_path, **kw)
    except Exception as e:
        if type(e).__name__ == "Evo2OptRefused":
            log(f"{PREFIX} EXIT mode={a.mode} model={a.model_name} n_items=0 status=kit-refused")
            return 3
        raise
    if a.mode not in KIT_MODES:
        line, bad = env_clean_line()
        if line is None:
            log(f"{PREFIX} ERROR: Cannot run the original Evo 2, because optimizations are already loaded: {bad}")
            return 2
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            log(line)
    log(f"{PREFIX} READY model={a.model_name} constructed. Scoring {len(recs)} sequences...")
    scored = iter(score(model, [s for _, s in recs if s], a.batch_size))
    # Empty sequences score NaN because upstream raises on them.
    scores = [next(scored) if s else math.nan for _, s in recs]
    n_bad = 0
    with new_scores_file(a.out_dir) as out:
        for i, ((rid, seq), sc) in enumerate(zip(recs, scores)):
            x = float(sc)
            if not math.isfinite(x):
                n_bad += 1
            out.write(
                json.dumps(
                    {
                        "id": rid,
                        "index": i,
                        "length": len(seq),
                        "score": x if math.isfinite(x) else None,
                        "score_hex": struct.pack("<f", x).hex(),
                    }
                )
                + "\n"
            )
    status = "ok" if n_bad == 0 else f"not-finite({n_bad}/{len(recs)})"
    kit = sys.modules.get("evo2_opt.kit")
    fell_back = (
        {"ran_as": "off"}
        if a.mode in KIT_MODES and not (kit and kit.record() and not kit._state["guard"].failed)
        else {}
    )
    with open(os.path.join(a.out_dir, "run.json"), "w", encoding="utf-8") as out:
        json.dump(
            {
                "model": a.model_name,
                "mode": a.mode,
                "batch_size": a.batch_size,
                "n_sequences": len(recs),
                "n_scored": len(recs) - n_bad,
                "status": status,
                **fell_back,
            },
            out,
        )
    log(
        f"{PREFIX} EXIT mode={fell_back.get('ran_as', a.mode)} model={a.model_name} n_items={len(recs)} status={status}"
    )
    return 0 if n_bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
