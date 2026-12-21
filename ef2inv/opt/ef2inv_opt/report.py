"""Format and print the kit's status lines on stderr, each prefixed `[ef2inv-opt]`."""

from __future__ import annotations

import re
import sys

PREFIX = "[ef2inv-opt]"


STATUS_LINE = re.compile(
    r"\[ef2inv-opt[^]]*\] (PHASE|PEAK|PEAK-NOTE|PATCH|MODEL-SWITCH|JIT|ready"
    r"|LEVER \S+ state=(on|off)(?!.*(cc_untuned|refused(_calls)?=))|EVIDENCE levers=(applied|stock) fallback=none"
    r"|ATTN .*require_fast_env=1|ENV-CLEAN ok|UPSTREAM-FIX \S+ applied)[\s:]"
)
QUIET = False  # When true, hide routine status lines.


def show(text: str, stream=None) -> None:
    if not (QUIET and STATUS_LINE.match(text)):
        (stream or sys.stderr).write(text)


def log(line: str, *, stream=None) -> None:
    show(f"{PREFIX} {line}\n", stream)
    (stream or sys.stderr).flush()


def _f(x, nd=3) -> str:
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return "nan"


def _join(xs) -> str:
    xs = list(xs or [])
    return ",".join(str(x).split(" ")[0] for x in xs) if xs else "none"


def alias_token(alias) -> str:
    return f" alias={alias}" if alias else ""


def active_line(mode, facts: dict) -> str:
    if QUIET:
        return f"ACTIVE mode={mode.name} gpu={facts.get('device') or 'none'}"
    sw = f"{facts.get('kit_switch_var', 'EF2_FAST_KIT')}={mode.kit_switch}" if mode.kit_switch else "none"
    ab = f" ablated={','.join(facts['ablated'])}" if facts.get("ablated") else ""
    return (
        f"ACTIVE mode={mode.name}{alias_token(facts.get('alias'))} route=subprocess tier={mode.tier} "
        f"esm={facts.get('esm', '?')} torch={facts.get('torch', '?')} "
        f"gpu={facts.get('device') or 'none'} kit_switch={sw} cache={facts.get('cache', 'unset')} "
        f"compile={facts.get('compile', 'stock')}{ab} line={mode.what}"
    )


def cuda_peaks(torch) -> tuple:
    """Return peak (allocated, reserved) CUDA memory in bytes, or (None, None) without CUDA."""
    cuda = getattr(torch, "cuda", None)
    if cuda is None or not cuda.is_available():
        return None, None
    return int(cuda.max_memory_allocated()), int(cuda.max_memory_reserved())


def peak_lines(item: str, seed, alloc_bytes, reserved_bytes) -> list:
    """Return the log lines that report one item's peak memory."""
    if alloc_bytes is None or reserved_bytes is None:
        return [f"PEAK-NOTE item={item} seed={seed} cuda=absent"]
    return [
        f"PEAK item={item} alloc_gib={alloc_bytes / 2**30:.2f} reserved_gib={reserved_bytes / 2**30:.2f}",
        f"PEAK-NOTE item={item} seed={seed}",
    ]


def attn_line(words: str, rec: dict, require: bool) -> str:
    x = (rec.get("xformers") or {}).get("version")
    ex = rec.get("require_exempt") or []
    return (
        f"ATTN {words} flash_attn={rec.get('flash_attn_version') or 'none'} "
        f"transformer_engine={rec.get('transformer_engine_version') or 'none'} xformers={x or 'none'} "
        f"require_fast_env={int(bool(require))}" + (f" exempt={','.join(e.split(' ')[0] for e in ex)}" if ex else "")
    )


def not_active_line(reason: str) -> str:
    return f"NOT ACTIVE reason={reason}"


def fast_env_line(mode_name: str, problems) -> str:
    """Return the notice that the expected attention, RoPE or MLP kernels are not in use."""
    return (
        f"WARNING: mode {mode_name} may be slower and give a different design, because some fast kernels are not in "
        f"use: {'; '.join(str(p) for p in problems)}"
    )


def note_line(what: str, consequence: str) -> str:
    """Return a NOTE line for a non-fatal condition and its consequence."""
    return f"NOTE {what} — {consequence}; proceeding"


def run_line(mode_name: str, target_name: str, target_len, binder_len, tokens, seed: int, steps: int) -> str:
    return (
        f"RUN mode={mode_name} target={target_name} target_len={target_len} binder_len={binder_len} tokens={tokens} "
        f"seed={seed} steps={steps}"
    )


def ready_line(ready_s, first_call_s, load_s) -> str:
    return f"ready t={_f(ready_s, 1)} first_call={_f(first_call_s, 1)} params_load={_f(load_s, 1)}"


def run_summary_line(target_name: str, seed, tokens, steps, timing: dict, loss_last, iptm, pdb_sha: str) -> str:
    fc = timing.get("first_calls_s") or []
    return (
        f"[run] target={target_name} seed={seed}: tokens {tokens} steps {steps} steady "
        f"{_f(timing.get('step_time_steady_median_s'))} s/step first_calls {','.join(_f(x, 1) for x in fc) or 'none'} "
        f"total {_f(timing.get('design_s'), 1)} s loss[-1]={_f(loss_last, 4)} iptm={_f(iptm, 4)} design.pdb "
        f"sha256={(pdb_sha or '?')[:16]}"
    )


def evidence_line(after: dict, mode_name: str) -> str:
    fb = [r for r in (after.get("fallback") or [])]
    return (
        f"EVIDENCE levers={'stock' if mode_name == 'off' else ('applied' if after.get('applied') else 'partial')} "
        f"fallback={_join(fb)} missing={_join([r for r in (after.get('refusals') or []) if r.startswith('missing')])} "
        f"refusals={len(after.get('refusals') or [])} events={len(after.get('events') or [])}"
        + composition_words(after)
        + (f" ablated={','.join(after['ablated'])}" if after.get("ablated") else "")
    )


def composition_words(after: dict) -> str:
    """Return the first model's kernel and graph settings as log fields, or '' if none."""
    ms = after.get("models") or []
    if not ms:
        return ""
    m = ms[0]
    pool = m.get("trunk_graph_pool")
    plan = m.get("bwd_ckpt") or {}
    esmc, pppl = after.get("esmc_graph") or m.get("esmc_graph"), after.get("pppl_graph")
    lm = ",".join(w for w, g in (("esmc", esmc), ("pppl", pppl)) if g) or "none"
    ks = (after.get("kernels") or {}).get("kernel_calls") or {}
    return (
        f" kernels={str(m.get('agk')).replace(' ', ',')} trimul={m.get('trimul_kernel', 'stock')} "
        f"kernel_calls={','.join(f'{k}:{v}' for k, v in sorted(ks.items())) or 'none'} "
        f"policy={plan.get('policy', 'none')} trunk_graphs="
        f"{(str(pool.get('slots')) + '/' + str(pool.get('n_slots'))) if pool else 'none'} lm_graphs={lm} "
        f"chunk={m.get('chunk_size', '?')}"
    )


def _word(v) -> str:
    return str(v).replace(" ", ",")


def lever_line(rec: dict) -> str:
    fb = ",".join(f"{k}:{v}" for k, v in sorted((rec.get("fallback") or {}).items())) or "none"
    served = rec.get("served")
    extra = "".join(f" {k}={_word(v)}" for k, v in (rec.get("extra") or {}).items())
    return (
        f"LEVER name={rec['name']} state={rec['state']} "
        f"served={'static' if served is None else served} fallback={fb}{extra}"
    )


def exit_line(rc: int, mode, evidence: str, out_dir: str, cache: str = "unset") -> str:
    return (
        f"EXIT rc={rc} mode={mode.name} kit_switch={mode.kit_switch or 'none'} evidence={evidence} "
        f"cache={cache} out={out_dir}"
    )


def cache_word(form: str, explicit: bool = False) -> str:
    """Return the `cache=` value, marked `+explicit` when the user set it."""
    return f"{form}{'+explicit' if explicit else ''}"
