"""Format and print borzoi_opt status lines to stderr, prefixed `[borzoi-opt]`."""

from __future__ import annotations

import os
import sys

PREFIX = "[borzoi-opt]"


def verbose() -> bool:
    return os.environ.get("MODEL_OPT_VERBOSE") == "1"


def _sha8(s) -> str:
    return str(s)[:8] if s else "none"


def _gpu(g) -> str:
    if not g:
        return "none"
    name = str(g.get("name") or "none").replace(" ", "_")
    return f"{name}({g.get('memory_mib')}MiB,cc{g.get('cc')})" if g.get("memory_mib") else name


def _kit_env(d) -> str:
    """Format the KIT_* environment variables as comma-separated `k=v` pairs."""
    d = {k: v for k, v in (d or {}).items() if k.startswith("KIT_")}
    return ",".join(f"{k}={v}" for k, v in sorted(d.items())) or "none"


def activation_line(rep: dict) -> str:
    rep = rep or {}
    mode = rep.get("mode")
    # Omit `gpu=` when the GPU wasn't looked up, as under `BORZOI_OPT`.
    gpu = f"gpu={_gpu(rep.get('gpu'))} " if rep.get("gpu") or rep.get("route") == "cli" else ""
    tf = (rep.get("versions") or {}).get("tensorflow")
    if not rep.get("ok", True) or (not rep.get("active") and not rep.get("dry_run") and mode != "off"):
        return f"{PREFIX} NOT ACTIVE: {rep.get('reason') or 'no reason given'} (mode={mode})"
    if mode == "off":
        st = rep.get("stock") or {}
        head = "DRY-RUN mode=off" if rep.get("dry_run") else "OFF"
        line = (
            f"{PREFIX} {head} route={rep.get('route')} entry={st.get('entry')} sha256={_sha8(st.get('sha256'))} "
            f"pinned={str(bool(st.get('pinned'))).lower()} {gpu}tensorflow={tf} "
            f"ignored_env={','.join(rep.get('env_stripped') or []) or 'none'}"
        )
    else:
        k = rep.get("kit") or {}
        head = f"DRY-RUN mode={mode}" if rep.get("dry_run") else f"ACTIVE mode={mode}"
        line = (
            f"{PREFIX} {head} route={rep.get('route')} kit={k.get('name')} writer={rep.get('writer')} "
            f"entry={rep.get('entry')} {gpu}tensorflow={tf} kit_env={_kit_env(rep.get('env'))} "
            f"det={'on' if rep.get('det') else 'off'}"
        )
    if not verbose():
        line = f"{PREFIX} {head} route={rep.get('route')} {gpu}tensorflow={tf} det={'on' if rep.get('det') else 'off'}"
    if rep.get("notes"):
        line += " notes=" + "; ".join(rep["notes"])
    return line


def hook_active_line(rep: dict, program: str, levers) -> str:
    """Return the import hook's status line, listing the program and optimizations if active."""
    line = activation_line(rep)
    if " ACTIVE " not in line:
        return line
    return line.replace(
        f" route={rep.get('route')} ", f" route=hook program={program or '-'} optimizations={','.join(levers)} ", 1
    )


def hook_exit_line(mode: str, program: str, forward: dict | None, onehot: dict | None) -> str:
    """Return the import hook's exit line with the forward-pass counters."""
    f = forward or {}
    fw = (
        " ".join(
            f"{k}={f.get(k, 0)}"
            for k in ("n_calls", "n_eager_calls", "n_graph_calls", "n_traces", "n_copy_free", "n_stock_calls")
        )
        if forward
        else "not installed (baskerville.seqnn never imported)"
    )
    return (
        f"{PREFIX} EXIT mode={mode} route=hook program={program or '-'} forward: {fw} "
        f"onehot={(onehot or {}).get('kit_onehot', 'none')}"
    )


def swap_line(mode: str, stock_entry: str, kit_entry: str) -> str:
    return f"{PREFIX} SWAP mode={mode} original={stock_entry} -> kit={kit_entry}"


ROUTED = "{prefix} ROUTED {detail} (not an error)"


def routed_line(detail: str) -> str:
    """Return the line reporting that an optimization fell back."""
    return ROUTED.format(prefix=PREFIX, detail=detail)


def runs_as_off_line(rep: dict) -> str:
    return (
        f"{PREFIX} WARNING: mode {rep['mode']} can't start, so running the original code instead, without the kit's "
        f"warnings or its saving of scores at SIGTERM: {rep['reason']}"
    )


def partial_line(partial, reasons) -> str:
    """Return the warning for a finished job in which some optimizations may not have run."""
    return (
        f"{PREFIX} WARNING: the job finished, but these optimizations may not have run: "
        f"{', '.join(partial)} — {'; '.join(reasons)}"
    )


def exit_line(
    mode: str,
    rc: int,
    stamp: dict | None = None,
    proof: dict | None = None,
    partial=None,
    allow_partial: bool = False,
    gated=None,
    routed=None,
) -> str:
    if mode == "off":
        ok = "ok" if (proof or {}).get("ok") else ("FAIL" if proof is not None else "none")
        after = (proof or {}).get("kit_modules_loaded_after") or []
        return f"{PREFIX} EXIT mode=off rc={rc} stock_proof={ok} kit_modules_after={','.join(after) or 'none'}"
    st = stamp or {}
    post = st.get("post") or {}
    writer = (post.get("writer") or {}).get("writer") if isinstance(post.get("writer"), dict) else post.get("writer")
    pool = st.get("pool")
    threads = pool.get("threads") if isinstance(pool, dict) else pool
    return (
        f"{PREFIX} EXIT mode={mode} rc={rc} kit={st.get('kit') or 'unknown'} "
        f"post_applies={str(st.get('post_applies')).lower()} writer={writer if writer is not None else 'none'} "
        f"pool={threads if threads is not None else 'none'} partial={','.join(partial) if partial else 'none'} "
        f"allow_partial={'on' if allow_partial else 'off'} gated={len(gated or [])} routed={len(routed or [])}"
    )


def log(line: str, stream=None) -> str:
    (stream or sys.stderr).write(line + "\n")
    (stream or sys.stderr).flush()
    return line


def log_verbose(line: str) -> None:
    if verbose():
        log(line)
