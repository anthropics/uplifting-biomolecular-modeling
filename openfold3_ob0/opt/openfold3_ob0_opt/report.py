"""Log lines for openfold3_ob0_opt, written to stderr by default."""

from __future__ import annotations

import functools
import os
import sys
import time

TAG = "openfold3_ob0-opt"
TEMPL_POLICY = ("consume", "upstream_0.5.0")
PREFIX = f"[{TAG}]"  # Must match `opt_core.report.prefix(TAG)`.
SHARDING_SCHEME = "rowpair"
DRY_RUN_OK = "dry run: nothing applied"
_T0 = time.monotonic()


def _join(items) -> str:
    from opt_core.report import join

    return join(items)


def gpu_label(gpu) -> str:
    if isinstance(gpu, dict):
        name = gpu.get("name")
        cc = gpu.get("cc")
        if not name:
            return "none"
        return f"{name}(cc{cc})" if cc else str(name)
    return str(gpu) if gpu else "none"


def ngpu_fields(rep: dict | None) -> str:
    """Return the `n_gpu` and `sharding` fields of the log lines."""
    from opt_core.mem import ngpu

    return ngpu.active_fields(int((rep or {}).get("n_gpu") or 1), SHARDING_SCHEME)


def levers_off_field(rep: dict | None) -> str:
    off = list((rep or {}).get("levers_off") or [])
    ro = list((rep or {}).get("reach_off") or [])
    return (f" levers_off={_join(off)}" if off else "") + (f" reach_off={_join(ro)}" if ro else "")


def compile_field(rep: dict | None) -> str:
    word = (rep or {}).get("compile")
    if not word:
        from .modes import COMPILE_STATE as word
    return f" compile={word}"


def activation_line(rep: dict | None) -> str:
    rep = rep or {}
    mode = rep.get("mode")
    if rep.get("active"):
        return (
            f"{PREFIX} ACTIVE mode={mode} line={rep.get('line_spelling') or rep.get('line') or '-'} "
            f"openfold3={rep.get('openfold3_version')} gpu={gpu_label(rep.get('gpu'))} "
            f"levers_requested={_join(rep.get('levers_requested'))} "
            f"hooks={rep.get('hooks_spelling') or _join(rep.get('hooks'))}"
            + (f" precision={rep['precision']}" if rep.get("precision") else "")
            + (
                (
                    f" {rep['size_gate']} gate={rep.get('gate_reason')} "
                    f"n_tokens={rep.get('n_tokens') if rep.get('n_tokens') is not None else 'unknown'}"
                )
                if rep.get("size_gate")
                else ""
            )
            + (
                f" {rep['conf_gate']} n_tokens={rep.get('n_tokens') if rep.get('n_tokens') is not None else 'unknown'}"
                if rep.get("conf_gate")
                else ""
            )
            + (
                f" {rep['of3o_gate']} n_tokens={rep.get('n_tokens') if rep.get('n_tokens') is not None else 'unknown'}"
                if rep.get("of3o_gate")
                else ""
            )
            + (
                f" {rep['reach_gate']} n_tokens={rep.get('n_tokens') if rep.get('n_tokens') is not None else 'unknown'}"
                if rep.get("reach_gate")
                else ""
            )
            + (f" {rep['conf_dtype']}" if rep.get("conf_dtype") else "")
            + (f" {rep['z_dtype']}" if rep.get("z_dtype") else "")
            + " "
            + ngpu_fields(rep)
            + compile_field(rep)
            + levers_off_field(rep)
            + (" notes=" + "; ".join(rep["notes"]) if rep.get("notes") else "")
        )
    if rep.get("dry_run") and rep.get("env") is not None:
        tg = rep.get("target_gpu")
        return (
            f"{PREFIX} DRY-RUN mode={mode} line={rep.get('line_spelling') or '-'} "
            f"openfold3={rep.get('openfold3_version')} gpu={gpu_label(rep.get('gpu'))}"
            + (f" target_gpu={tg}" if tg else "")
            + f" levers_requested={_join(rep.get('levers_requested'))} "
            f"hooks={rep.get('hooks_spelling') or _join(rep.get('hooks'))} env_vars={len(rep.get('env') or {})}"
            + (f" precision={rep['precision']}" if rep.get("precision") else "")
            + (f" {rep['size_gate']} gate={rep.get('gate_reason')}" if rep.get("size_gate") else "")
            + (f" {rep['conf_gate']}" if rep.get("conf_gate") else "")
            + (f" {rep['of3o_gate']}" if rep.get("of3o_gate") else "")
            + (f" {rep['reach_gate']}" if rep.get("reach_gate") else "")
            + (f" {rep['conf_dtype']}" if rep.get("conf_dtype") else "")
            + (f" {rep['z_dtype']}" if rep.get("z_dtype") else "")
            + " "
            + ngpu_fields(rep)
            + compile_field(rep)
            + levers_off_field(rep)
            + (f" refused={rep.get('reason')}" if rep.get("reason") and rep.get("reason") != DRY_RUN_OK else "")
            + (" notes=" + "; ".join(rep["notes"]) if rep.get("notes") else "")
        )
    reason = rep.get("reason") or "no reason given by openfold3_ob0_opt.enable()"
    return f"{PREFIX} NOT ACTIVE: {reason}" + (f" (mode={mode})" if mode else "")


def process_role() -> str:
    """Return `worker` in a process started by multiprocessing, else `main`."""
    try:
        import multiprocessing

        if multiprocessing.parent_process() is not None:
            return "worker"
    except Exception:  # noqa: BLE001
        pass
    orig = " ".join(getattr(sys, "orig_argv", None) or sys.argv or [])
    if "from multiprocessing." in orig:
        return "worker"
    return "main"


WORKER_WORD = "WORKER"


def log_activation(rep: dict | None, stream=None) -> str:
    """Log activation from the main process and return the activation line.

    Child processes print only a failure to activate, tagged `WORKER`.
    """
    line = activation_line(rep)
    rep = rep or {}
    if not rep.get("logged"):
        child = bool(rep.get("inherited")) or process_role() != "main"
        if not child:
            if (
                not rep
                or rep.get("notes")
                or not (rep.get("active") or rep.get("reason") == DRY_RUN_OK)
                or os.environ.get("MODEL_OPT_VERBOSE") == "1"
            ):
                print(line, file=stream or sys.stderr, flush=True)
            elif rep.get("active"):
                unsized = rep.get("trigger") and rep.get("mode") != "fast" and "n_tok_unknown" in line
                slower = " Small inputs run slower this way than with 'run.sh pred'." if unsized else ""
                print(f"{PREFIX} Running with --mode {rep.get('mode')}.{slower}", file=stream or sys.stderr, flush=True)
        elif not rep.get("active") and rep.get("reason") != DRY_RUN_OK:
            print(line.replace(f"{PREFIX} ", f"{PREFIX} {WORKER_WORD} ", 1), file=stream or sys.stderr, flush=True)
    return line


MODEL_MODULE = "openfold3.projects.of3_all_atom.model"
MODEL_CLASS = "OpenFold3"
FORWARD_TIME_WORDS = "Model forward time:"
PHASE_WORDS = "PHASE"
TRUNK_METHOD = "run_trunk"
ROLLOUT_METHOD = "_rollout"
SAMPLER_ATTR = "sample_diffusion"


def forward_time_line(seconds: float, item: str, seed, tokens: int, route: str) -> str:
    return f"{PREFIX} {FORWARD_TIME_WORDS} {seconds:.2f}s item={item} seed={seed} tokens={tokens} route={route}"


def pass_seed() -> int:
    """Return torch's initial seed, or 0 if torch is not loaded."""
    torch = sys.modules.get("torch")
    try:
        return int(torch.initial_seed()) if torch is not None else 0
    except Exception:  # noqa: BLE001
        return 0


def batch_item(batch) -> tuple:
    """Return (item, seed, tokens) from an upstream predict batch."""
    item, seed, tokens = "?", None, -1
    try:
        q = batch.get("query_id") if hasattr(batch, "get") else None
        if q is not None:
            item = ("_".join(str(x) for x in q) if isinstance(q, (list, tuple)) else str(q)).replace(" ", "_") or "?"
    except Exception:  # noqa: BLE001
        pass
    try:
        sd = batch.get("seed") if hasattr(batch, "get") else None
        if sd is not None:
            if hasattr(sd, "flatten") and hasattr(sd, "shape"):
                sd = sd.flatten()[0]
                sd = sd.item() if hasattr(sd, "item") else sd
            elif isinstance(sd, (list, tuple)):
                sd = sd[0] if sd else "?"
            seed = int(sd) if float(sd).is_integer() else None
    except Exception:  # noqa: BLE001
        seed = None
    if seed is None or seed < 0:
        seed = pass_seed()
    try:
        tm = batch.get("token_mask") if hasattr(batch, "get") else None
        if tm is not None and hasattr(tm, "shape"):
            tokens = int(tm.shape[-1])
    except Exception:  # noqa: BLE001
        pass
    return item, seed, tokens


def _device_sync():
    torch = sys.modules.get("torch")
    try:
        if torch is not None and torch.cuda.is_available():
            return torch.cuda.synchronize
    except Exception:  # noqa: BLE001
        pass
    return lambda: None


def phase_line(item: str, seed, route: str, total: float, trunk=None, sampler=None, conf=None, lm=None) -> str:
    def f(v, absent):
        return absent if v is None else f"{v:.3f}"

    return (
        f"{PREFIX} {PHASE_WORDS} item={item} lm_s={f(lm, '-')} trunk_s={f(trunk, 'NA')} sampler_s={f(sampler, 'NA')} "
        f"conf_s={f(conf, 'NA')} total_s={total:.3f} seed={seed} route={route}"
    )


_PHASE = {"acc": None, "notes": set()}  # Accumulator for the item in flight, and PHASE-NOTE keys already printed.


def _phase_note(phase: str, reason: str, route: str) -> None:
    key = (phase, reason)
    if key in _PHASE["notes"]:
        return
    _PHASE["notes"].add(key)
    print(f"{PREFIX} PHASE-NOTE {phase} not separable: {reason} route={route}", file=sys.stderr, flush=True)


def _phase_timed(key: str, fn, *a, **k):
    """Call fn between device syncs and add its time to the current item's `key` phase."""
    acc = _PHASE["acc"]
    if acc is None:
        return fn(*a, **k)
    sync = acc["sync"]
    sync()
    t0 = time.perf_counter()
    try:
        return fn(*a, **k)
    finally:
        sync()
        acc[key][0] += time.perf_counter() - t0
        acc[key][1] += 1


def _phase_method(key: str, name: str, model, /, *a, **k):
    return _phase_timed(key, getattr(type(model), name), model, *a, **k)


def _sampler_pre(module, args):
    acc = _PHASE["acc"]
    if acc is not None:
        acc["sync"]()
        acc["sampler_t0"] = time.perf_counter()


def _sampler_post(module, args, output):
    acc = _PHASE["acc"]
    if acc is not None and acc.get("sampler_t0") is not None:
        acc["sync"]()
        acc["sampler"][0] += time.perf_counter() - acc.pop("sampler_t0")
        acc["sampler"][1] += 1


def _phase_attach(model) -> dict:
    """Install per-instance phase timers and return {phase: timed method name}.

    Class attributes stay untouched because optimizations patch and compare them by identity. The
    wrappers look up the class method at each call, so later replacements still run.
    """
    rec = getattr(model, "_of3_phase_timers", None)
    if rec is not None:
        return rec
    rec = {}
    cls = type(model)
    for key, name in (("trunk", TRUNK_METHOD), ("rollout", ROLLOUT_METHOD)):
        # Don't overwrite a method that the user set on the instance.
        if not callable(getattr(cls, name, None)) or name in getattr(model, "__dict__", ()):
            continue
        try:
            # Use partial so that after a deepcopy the timer calls the copied model.
            setattr(model, name, functools.partial(_phase_method, key, name, model))
            rec[key] = f"{cls.__module__}.{cls.__qualname__}.{name}"
        except Exception:  # noqa: BLE001
            pass
    sd = getattr(model, SAMPLER_ATTR, None)
    if sd is not None and hasattr(sd, "register_forward_pre_hook") and hasattr(sd, "register_forward_hook"):
        try:
            sd.register_forward_pre_hook(_sampler_pre)
            sd.register_forward_hook(_sampler_post)
            rec["sampler"] = f"{type(sd).__module__}.{type(sd).__qualname__}.__call__"
        except Exception:  # noqa: BLE001
            pass
    try:
        setattr(model, "_of3_phase_timers", rec)
    except Exception:  # noqa: BLE001
        pass
    return rec


def _phase_values(acc: dict, rec: dict, total: float, route: str) -> dict:
    """Return trunk, sampler and conf seconds for one item, or None where unmeasured."""
    trunk = acc["trunk"][0] if acc["trunk"][1] else None
    sampler = acc["sampler"][0] if acc["sampler"][1] else None
    rollout = acc["rollout"][0] if acc["rollout"][1] else None
    conf = None
    if trunk is None:
        _phase_note(
            "trunk",
            f"{TRUNK_METHOD} not called through the model instance "
            f"({'no such method' if 'trunk' not in rec else 'the mode calls the trunk directly'})",
            route,
        )
    if sampler is None:
        _phase_note(
            "sampler",
            f"{SAMPLER_ATTR} module call not observed "
            f"({'no hookable module' if 'sampler' not in rec else 'the mode bypasses Module.__call__'})",
            route,
        )
    if rollout is None:
        _phase_note(
            "conf",
            f"conf needs {ROLLOUT_METHOD}, which was not called through the model instance "
            f"({'no such method' if 'rollout' not in rec else 'the mode calls the rollout directly'})",
            route,
        )
    elif sampler is None:
        _phase_note("conf", f"sampler not observed inside {ROLLOUT_METHOD}", route)
    else:
        conf = rollout - sampler
        if conf < 0:
            _phase_note(
                "conf", f"sampler time exceeds {ROLLOUT_METHOD} time (sampler called outside the rollout)", route
            )
            conf = None
    s = sum(v for v in (trunk, sampler, conf) if v is not None)
    if s > total * 1.001 + 1e-3:
        print(
            f"{PREFIX} PHASE-NOTE sum>total: trunk+sampler+conf={s:.3f} total={total:.3f} route={route}",
            file=sys.stderr,
            flush=True,
        )
    return {"trunk": trunk, "sampler": sampler, "conf": conf}


def wrap_forward_timer(cls, route: str) -> bool:
    """Wrap `cls.forward` once to log timing for each predicted item."""
    fwd = getattr(cls, "forward", None)
    if fwd is None or getattr(fwd, "_of3_forward_timer", False):
        return False

    def forward(self, batch, *a, _orig=fwd, _route=route, **k):
        sync = _device_sync()
        rec = _phase_attach(self)
        acc = {"sync": sync, "trunk": [0.0, 0], "rollout": [0.0, 0], "sampler": [0.0, 0]}
        _PHASE["acc"] = acc
        try:
            sync()
            t0 = time.perf_counter()
            out = _orig(self, batch, *a, **k)
            sync()
            total = time.perf_counter() - t0
        finally:
            _PHASE["acc"] = None
        item, seed, tokens = batch_item(batch)
        try:
            from . import templ_census as _templ_census

            _templ_census.observe(item, batch)
        except Exception:  # noqa: BLE001  # Template statistics errors must not suppress the forward-time line.
            pass
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            print(forward_time_line(total, item, seed, tokens, _route), file=sys.stderr, flush=True)
        else:
            print(f"{PREFIX} Predicted {item} (seed {seed}) in {total:.1f} s.", file=sys.stderr, flush=True)
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            print(
                phase_line(item, seed, _route, total, **_phase_values(acc, rec, total, _route)),
                file=sys.stderr,
                flush=True,
            )
        return out

    forward._of3_forward_timer = True
    forward.__wrapped__ = fwd
    cls.forward = forward
    return True


def install_forward_timer(route: str) -> dict:
    """Wrap upstream's OpenFold3.forward with the timer and return the install status."""
    rec = {"target": f"{MODEL_MODULE}.{MODEL_CLASS}.forward", "words": FORWARD_TIME_WORDS, "route": route}
    try:
        import importlib

        cls = getattr(importlib.import_module(MODEL_MODULE), MODEL_CLASS)
        wrap_forward_timer(cls, route)
        rec["installed"] = bool(getattr(cls.forward, "_of3_forward_timer", False))
    except Exception as e:  # noqa: BLE001
        rec.update(installed=False, error=f"{type(e).__name__}: {e}")
        print(f"{PREFIX} failed to install the forward timer ({route}): {rec['error']}", file=sys.stderr, flush=True)
    return rec


def ready_line(t: float | None = None) -> str:
    return f"{PREFIX} ready t={(time.monotonic() - _T0) if t is None else t:.1f}"


def log_ready(stream=None) -> str:
    line = ready_line()
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(line, file=stream or sys.stderr, flush=True)
    return line


FALLBACK_SOURCES = (  # (module, label, reader) for each source of fallback counts.
    ("of3_graphs", "cuda_graphs", lambda m: m.fallbacks()),
    ("of3t_levers", "trunk_kernels", lambda m: m.fallbacks()),
    ("of3t_paircache", "paircache", lambda m: m.fallbacks()),
    ("of3_offload", "offload", lambda m: (m.census() or {}).get("fallbacks") or {}),
    ("openfold3_ob0_opt.cells.pairfused", "cells", lambda m: m.fallbacks()),
    ("openfold3_ob0_opt.cells.rollout", "rollout", lambda m: m.fallbacks()),
    ("openfold3_ob0_opt.cells.dit_attn", "dit_attn", lambda m: m.fallbacks()),
    ("openfold3_ob0_opt.tp", "tp", lambda m: m.fallbacks()),
    ("openfold3_ob0_opt.tp_rowpair.core", "tp", lambda m: m.fallbacks()),
    ("openfold3_ob0_opt.templ_census", "templates_dropped", lambda m: m.fallbacks()),
)


def fallback_census() -> dict:
    """Return this process's fallback counts keyed `<label>:<reason>`."""
    out = {}
    for modname, label, reader in FALLBACK_SOURCES:
        m = sys.modules.get(modname)
        if m is None:
            continue
        try:
            rec = reader(m) or {}
        except Exception:  # noqa: BLE001
            out[f"{label}:unreadable"] = 1
            continue
        for reason, n in rec.items():
            try:
                n = int(n)
            except (TypeError, ValueError):
                continue
            if n > 0:
                out[f"{label}:{reason}"] = n
    return out


def fallback_word() -> str:
    """Format the fallback counts as sorted `label:reason=n` entries, or `none`."""
    c = fallback_census()
    return "none" if not c else ",".join(f"{k}={v}" for k, v in sorted(c.items()))


def _numbers(d: dict, prefix: str) -> dict:
    """Return numeric entries of `d`, flattening one level of nested dicts."""
    out = {}
    for k, v in d.items():
        if isinstance(v, bool):
            continue
        if isinstance(v, (int, float)):
            out[f"{prefix}{k}"] = v
        elif isinstance(v, dict):
            out.update(
                {
                    f"{prefix}{k}_{kk}": vv
                    for kk, vv in v.items()
                    if isinstance(vv, (int, float)) and not isinstance(vv, bool)
                }
            )
    return out


def kit_counters() -> dict:
    """Collect CUDA memory peaks and counters from the loaded kit modules."""
    out = {"fallbacks": fallback_word()}
    torch = sys.modules.get("torch")
    if (
        torch is not None
        and getattr(torch, "cuda", None) is not None
        and torch.cuda.is_available()
        and torch.cuda.is_initialized()
    ):
        try:
            out["cuda_max_reserved_mib"] = int(torch.cuda.max_memory_reserved() // 2**20)
            out["cuda_max_allocated_mib"] = int(torch.cuda.max_memory_allocated() // 2**20)
        except Exception:
            out["cuda_max_reserved_mib"] = "unreadable"
    m = sys.modules.get("of3_graphs")
    st = getattr(m, "_STATE", None)
    if isinstance(st, dict) and isinstance(st.get("stats"), dict):
        # Skip fallback counts, which `fallback_word` already reports.
        out.update(
            {k: v for k, v in _numbers(st["stats"], "").items() if k != "fallbacks" and not k.startswith("fallback:")}
        )
    for mod, prefix, attrs in (("of3t_paircache", "paircache_", ("STATS",)), ("of3t_levers", "of3t_", ("STATS",))):
        mm = sys.modules.get(mod)
        for attr in attrs:
            s = getattr(mm, attr, None)
            if isinstance(s, dict):
                out.update(_numbers(s, prefix))
                break
    om = sys.modules.get("of3_offload")
    if om is not None and callable(getattr(om, "census", None)):
        try:
            oc = om.census()
            out["offload_fallbacks"] = sum((oc.get("fallbacks") or {}).values())
            out["offload_pageable"] = sum((oc.get("pageable") or {}).values())
            out["offload_conf_native"] = int((oc.get("conf_census") or {}).get("native_fallback_elements", 0))
            out["offload_conf"] = (oc.get("conf") or {}).get("path") or "-"
        except Exception:
            out["offload_census"] = "unreadable"
    tg = sys.modules.get("openfold3_ob0_opt.templ_guard")
    if tg is not None and tg.CENSUS.get("installed"):
        out.update(tg.counters())
    tc = sys.modules.get("openfold3_ob0_opt.templ_census")
    if tc is not None:
        out.update(tc.counters())
    return out


def partial_label(rep: dict | None) -> str:
    """Return a `PARTIAL: ...` label if the report marks the run partial, else ''."""
    rep = rep or {}
    if not rep.get("partial"):
        return ""
    what = []
    if rep.get("levers_unavailable"):
        what.append("unavailable " + _join(rep["levers_unavailable"]))
    what += list(rep.get("off_carrier") or [])
    what += list(rep.get("offload_events") or [])
    return "PARTIAL: " + "; ".join(what)


def exit_tally_line(rep: dict | None, instances: int | None = None) -> str:
    """Build the exit line, followed by any per-optimization status lines."""
    rep = rep or {}
    c = kit_counters()
    body = " ".join(f"{k}={v}" for k, v in c.items()) or "counters=none"
    aor = rep.get("arm_complete")
    levers = ""
    if rep.get("active"):
        levers = (
            f" levers_applied={_join(rep.get('levers_applied'))} "
            f"levers_unavailable={_join(rep.get('levers_unavailable'))} "
            f"levers_pending={_join(rep.get('levers_pending'))} "
            f"arm_complete={'pending' if aor is None else str(bool(aor)).lower()}"
        )
        pl = partial_label(rep)
        if pl:
            levers += " " + pl
    if rep.get("active"):
        levers += " " + ngpu_fields(rep) + levers_off_field(rep)
    line = (
        f"{PREFIX} exit mode={rep.get('mode')} line={rep.get('line') or '-'} "
        f"instances={instances if instances is not None else '-'}{levers} {body}"
    )
    return "\n".join([line] + lever_lines(rep))


def lever_lines(rep: dict | None) -> list:
    """Return one status line per optimization, or [] when inactive."""
    rep = rep or {}
    if not rep.get("active"):
        return []
    from opt_core.report import lever_line

    from . import modes
    from .registry import LEVERS, STRATEGY

    applied, unavailable = set(rep.get("levers_applied") or ()), set(rep.get("levers_unavailable") or ())
    requested = set(rep.get("levers_requested") or ())
    gate_reason = rep.get("gate_reason")
    gated_off = bool(rep.get("size_gate")) and not str(rep.get("size_gate")).endswith("=capture")
    conf_reason = rep.get("conf_reason")
    line_key = (rep.get("mode"), rep.get("line"))
    conf_line = (
        set(modes.LINES[line_key].levers) & set(modes.CONF_LEVERS) if conf_reason and line_key in modes.LINES else set()
    )
    of3o_reason = rep.get("of3o_reason")
    of3o_line = (
        set(modes.LINES[line_key].levers) & set(modes.OF3O_UNIT_LEVERS)
        if of3o_reason and line_key in modes.LINES
        else set()
    )
    reach_off = set(rep.get("reach_off") or ())
    left_off = set(rep.get("levers_off") or ())
    out = []
    for name, lever in LEVERS.items():
        if name in applied:
            state, reason = "on", None
        elif name in requested:
            if name in unavailable:
                from . import stack as _stack  # Local import because stack imports this module.

                cause = _stack._offload_fn_detail(name)
                state, reason = "skipped", (f"unavailable:{cause}" if cause else "unavailable")
            else:
                state, reason = "skipped", "pending"
        else:
            state, reason = (
                "off",
                (
                    "levers_off"
                    if name in left_off
                    else modes.REACH_GATE_REASON
                    if name in reach_off
                    else "graph_gate"
                    if gated_off and name in modes.GRAPHS_LEVERS
                    else (
                        "of3o_gate"
                        if name in of3o_line and str(of3o_reason).startswith("aside")
                        else ("conf_gate" if name in conf_line else "not_in_line")
                    )
                ),
            )
        origin = "core" if name in (rep.get("core_routes") or ()) else "kit"
        fields = dict(impl=lever.kit, origin=origin, mode=rep.get("mode"), line=rep.get("line") or "-", tier=lever.tier)
        if name == "cuda_graphs" and gate_reason:
            fields.update(
                gate=gate_reason,
                n_tokens=rep.get("n_tokens") if rep.get("n_tokens") is not None else "unknown",
                cap=("none" if rep.get("graphs_cap") is None else rep.get("graphs_cap")),
            )
        if name == "cuda_graphs" and state == "on":
            gm = sys.modules.get("of3_graphs")
            keep_on = (
                gm.keep_enabled()
                if gm is not None and callable(getattr(gm, "keep_enabled", None))
                else (os.environ.get(modes.ENV_GRAPHS_KEEP, "") or "1") not in ("0", "off", "false", "no")
            )
            gst = (getattr(gm, "_STATE", None) or {}).get("stats") or {}
            fields.update(
                keep="on" if keep_on else "off",
                captures=int(gst.get("captures", 0)),
                kept=int(gst.get("kept", 0)),
                gen_drops=int(gst.get("gen_drops", 0)),
            )
        strategy = STRATEGY.get(name)
        if name == "tp_shard_s":
            from opt_core.mem import ngpu

            strategy = ngpu.TP_LEVER
            fields.update(ngpu.active_pairs(int(rep.get("n_gpu") or 1), SHARDING_SCHEME))
        if name in ("tp_triatt", "tp_trimul") and name in requested:
            m = sys.modules.get("openfold3_ob0_opt.tp_rowpair.pairstack")
            if name == "tp_triatt":
                tc = m.triatt_census() if m is not None else {}
                fields.update(kernel=tc.get("kernel") or "-", calls=tc.get("calls", 0))
            else:
                tc = m.trimul_census() if m is not None else {}
                fields.update(
                    kernels=tc.get("kernels") or "-", cells=tc.get("cells") or "-", k1_impl=tc.get("k1_impl") or "-"
                )
            fields.update(
                served=tc.get("served", 0),
                fallback=tc.get("fallback", 0),
                fallback_by=",".join(f"{k}:{v}" for k, v in sorted((tc.get("fallback_by") or {}).items())) or "none",
            )
        if name in conf_line:
            fields.update(
                gate=conf_reason,
                n_tokens=rep.get("n_tokens") if rep.get("n_tokens") is not None else "unknown",
                min_tokens=modes.CONF_MIN_TOKENS,
            )
        if name in reach_off:
            fields.update(
                gate=rep.get("reach_reason"),
                n_tokens=rep.get("n_tokens") if rep.get("n_tokens") is not None else "unknown",
                min_tokens=("none" if rep.get("reach_min_tokens") is None else rep.get("reach_min_tokens")),
            )
        if name in of3o_line:
            fields.update(
                gate=of3o_reason,
                n_tokens=rep.get("n_tokens") if rep.get("n_tokens") is not None else "unknown",
                min_tokens=("none" if rep.get("of3o_min_tokens") is None else rep.get("of3o_min_tokens")),
            )
        out.append(lever_line(TAG, name, state, reason=reason, strategy=strategy, **fields))
    if rep.get("mode") == "fast":
        prec = rep.get("precision") or "fp32"
        out.append(
            lever_line(
                TAG,
                "precision_bf16",
                "on" if prec == modes.FAST_PRECISION else "off",
                reason=(None if prec == modes.FAST_PRECISION else "not_selected"),
                impl="pl_trainer_args.precision:bf16-mixed",
                origin="kit",
                mode="fast",
                line=rep.get("line") or "-",
                tier="tolerance",
            )
        )
    return out


def exit_code(e: SystemExit) -> int:
    """Return the exit code the interpreter would use for a SystemExit."""
    return 0 if e.code is None else (e.code if isinstance(e.code, int) else 1)


def register_exit_tally(status_fn, instances_fn, inherited: bool = False) -> None:
    """Register the exit summary in the main process.

    Call this before the kit hooks register their atexit handlers so that the summary prints last.
    """
    if inherited or process_role() != "main":
        return
    from opt_core.report import register_exit_tally as _register

    _register(TAG, lambda: exit_tally_line(status_fn(), instances_fn()), verbose_only=True)
