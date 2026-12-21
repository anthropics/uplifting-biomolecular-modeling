"""Build the status lines that e1_opt prints, and the regexes that match them."""

from __future__ import annotations

import atexit
import os
import re
import sys


PREFIX = "[e1-opt]"
STOCK_PREFIX = "[e1-opt off]"

RE_ACTIVE = re.compile(
    r"^\[e1-opt\] ACTIVE mode=(?P<mode>\S+) variant=(?P<variant>\S+) (?:kit=(?P<kit>\S+) kit_mode=(?P<kit_mode>\S+) )?"
    r"gpu=(?P<gpu>.+?)(?: stack=(?P<stack>\S+) package=(?P<package>\S+)(?P<rest>( \S+=\S*)*?))?(?: notes=\"(?P<notes>[^\"]*)\")?$"
)
RE_NOT_ACTIVE = re.compile(r"^\[e1-opt\] NOT ACTIVE: (?P<reason>.+)$")
RE_OFF = re.compile(
    r"^\[e1-opt\] NOT ACTIVE: running the original E1 without optimizations "
    r"\(mode=off variant=(?P<variant>\S+)\)(?: notes=\"(?P<notes>[^\"]*)\")?$"
)
RE_DRY_RUN = re.compile(
    r"^\[e1-opt\] DRY-RUN mode=(?P<mode>\S+) variant=(?P<variant>\S+) .*error=(?P<would_refuse>.+)$"
)
RE_STRIPPED = re.compile(r"^\[e1-opt\] Variables not passed on to E1: (?P<names>\S+)$")
RE_ENV_CLEAN = re.compile(
    r"^\[e1-opt off\] Environment check passed: absent=(?P<absent>\S+) kit_modules=none kit_dirs=none$"
)
RE_READY = re.compile(r"^\[e1-opt\] ready variant=(?P<variant>\S+) t=(?P<t>[0-9.]+)$")
RE_SCORE = re.compile(r"^\[e1-opt( off)?\] Time for (?P<item>\S+): (?P<s>[0-9.]+)s$")
RE_EXIT = re.compile(
    r"^\[e1-opt\] EXIT mode=(?P<mode>\S+) variant=(?P<variant>\S+) complete=(?P<complete>[01]) kernels_fallback=(?P<kernels_fallback>\S+) rc=(?P<rc>-?\d+)$"
)
RE_WARM = re.compile(r"^\[e1-opt\] WARM (?P<status>PASS|FAIL) mode=(?P<mode>\S+) variant=(?P<variant>\S+)( \S+=\S*)*$")
KIT_PREFIX = "[e1-opt exact]"  # Prefix of the KERNELS line in mode `exact`.
# Accelerator fields of the KERNELS line, in order. Must match accel.ACCELERATORS and modes.KERNELS_ALL.
KERNELS_ACCELERATORS = ("flash_attn", "hub_layernorm", "flex_attention")
KERNELS_RUNNERS = ("off", "exact")  # Entries after the first must match modes.KIT_MODES.
KERNELS_ROUTES = ("stock", "default", "exact")  # Must match accel.ROUTES.
_RUNNER, _ROUTE = "|".join(KERNELS_RUNNERS), "|".join(KERNELS_ROUTES)
RE_KERNELS = re.compile(
    r"^\[e1-opt (?P<runner>" + _RUNNER + r")\] KERNELS route=(?P<route>" + _ROUTE + r") flash_attn=(?P<flash_attn>\S+) "
    r"hub_layernorm=(?P<hub_layernorm>\S+) flex_attention=(?P<flex_attention>\S+) site=(?P<site>\S+) upstream_says=(?P<upstream_says>\S+)$"
)

OFF_REASON = "running the original E1 without optimizations"

# Routine lines, printed only if verbose or in a subprocess.
RE_ROUTINE = re.compile(
    r"\[e1-opt(?: \w+)?\] (?:KIT |ready |Variables not passed on |Environment check passed"
    r"|OPTIMIZATION (?!.* note=).* state=on$|KERNELS route=\S+(?: \w+=engaged:\S+){3} |EXIT .* kernels_fallback=none rc=0$)"
)
IN_SUBPROCESS = False  # When true, print every line for the parent process to filter.


def weights_line(rec: dict, pins) -> str:
    return f"{PREFIX} {pins.weights_words(rec)}"


def warn_twice(text: str) -> None:
    """Print a warning immediately and again at exit."""
    emit(line := f"{PREFIX} WARNING: {text}", sys.stderr)
    atexit.register(lambda: emit(line, sys.stderr))


def verbose() -> bool:
    return os.environ.get("MODEL_OPT_VERBOSE") == "1"


def fell_back(lines) -> bool:
    """Return True if these lines of a run say that it went on with the original code."""
    return any(re.search("SPEED-UP OFF: (all optimizations|optimized forward pass: it failed)", line) for line in lines)


def should_print(line: str) -> bool:
    return IN_SUBPROCESS or verbose() or not RE_ROUTINE.match(line)


def emit(line: str, stream=None) -> None:
    if not should_print(line):
        return
    stream = sys.stdout if stream is None else stream
    stream.write(line + "\n")
    stream.flush()


def _kv(k, v) -> str:
    s = "none" if v is None else str(v)
    return f"{k}={s.replace(' ', '_') if k != 'gpu' else s}"


def _fields(rep: dict, extra_keys=()) -> str:
    """Format the optional `key=value` fields of a status line."""
    out = []
    for k in extra_keys:
        key, name = k if isinstance(k, tuple) else (k, k)
        if key in rep and rep[key] is not None:
            out.append(_kv(name, rep[key]))
    return (" " + " ".join(out)) if out else ""


EXTRA_KEYS = (("card", "gpu_type"), "mib", "sm", "det", ("pins_summary", "pins"), "route")


def _notes(rep: dict) -> str:
    """Format the quoted `notes` field, if there are any notes."""
    notes = [str(n).replace('"', "'") for n in (rep.get("notes") or []) if n]
    return f' notes="{"; ".join(notes)}"' if notes else ""


def active_line(rep: dict) -> str:
    gpu = (rep.get("gpu") or {}).get("name") if isinstance(rep.get("gpu"), dict) else rep.get("gpu")
    if not verbose():
        return f"{PREFIX} ACTIVE mode={rep.get('mode')} variant={rep.get('variant')} gpu={gpu}" + _notes(rep)
    return (
        f"{PREFIX} ACTIVE mode={rep.get('mode')} variant={rep.get('variant')} kit={rep.get('kit')} "
        f"kit_mode={rep.get('kit_mode')} gpu={gpu} stack={rep.get('stack_key')} package={rep.get('package_version')}"
        + _fields(rep, EXTRA_KEYS)
        + _notes(rep)
    )


def off_line(variant, rep: dict = None) -> str:
    return f"{PREFIX} NOT ACTIVE: {OFF_REASON} (mode=off variant={variant})" + _notes(rep or {})


def stripped_line(names) -> str:
    return f"{PREFIX} Variables not passed on to E1: {','.join(names)}"


def not_active_line(reason: str) -> str:
    return f"{PREFIX} NOT ACTIVE: {reason}"


def dry_run_line(rep: dict) -> str:
    gpu = (rep.get("gpu") or {}).get("name") if isinstance(rep.get("gpu"), dict) else rep.get("gpu")
    wr = rep.get("would_refuse") or "none"
    return (
        f"{PREFIX} DRY-RUN mode={rep.get('mode')} variant={rep.get('variant')} kit={rep.get('kit')} "
        f"kit_mode={rep.get('kit_mode')} gpu={gpu} stack={rep.get('stack_key')} package={rep.get('package_version')}"
        + _fields(rep, EXTRA_KEYS)
        + _notes(rep)
        + f" error={wr}"
    )


def activation_line(rep: dict) -> str:
    """Return the status line for the activation report `rep`."""
    if rep.get("dry_run"):
        return dry_run_line(rep)
    if rep.get("active"):
        return active_line(rep)
    if rep.get("mode") == "off" and rep.get("reason") == OFF_REASON:
        return off_line(rep.get("variant"), rep)
    return not_active_line(rep.get("reason") or "unknown reason")


def env_clean_line(absent) -> str:
    return (
        f"{STOCK_PREFIX} Environment check passed: absent={','.join(absent) if absent else 'none'} "
        "kit_modules=none kit_dirs=none"
    )


def ready_line(variant, t_s: float) -> str:
    return f"{PREFIX} ready variant={variant} t={t_s:.2f}"


def score_line(item: str, wall_s: float, stock: bool = False) -> str:
    return f"{STOCK_PREFIX if stock else PREFIX} Time for {item}: {wall_s:.2f}s"


def exit_line(mode, variant, *, complete: bool, kernels_fallback=(), rc: int) -> str:
    return (
        f"{PREFIX} EXIT mode={mode} variant={variant} complete={int(bool(complete))} "
        f"kernels_fallback={','.join(kernels_fallback) or 'none'} rc={int(rc)}"
    )


def warm_line(status: str, mode, variant, **fields) -> str:
    return f"{PREFIX} WARM {status} mode={mode} variant={variant}" + _fields(fields, tuple(fields))


def error_line(msg: str) -> str:
    return f"{PREFIX} ERROR: {msg}"


def kernels_prefix(mode: str) -> str:
    return STOCK_PREFIX if mode == "off" else f"[e1-opt {mode}]"


def kernels_line(mode: str, route: str, words: dict, site, upstream_says) -> str:
    """Format the KERNELS line showing which kernel each accelerator resolved to."""
    acc = " ".join(_kv(a, words.get(a, "absent(not_read)")) for a in KERNELS_ACCELERATORS)
    return (
        f"{kernels_prefix(mode)} KERNELS route={route} {acc} {_kv('site', site)} "
        f"upstream_says={'none' if upstream_says is None else upstream_says}"
    )
