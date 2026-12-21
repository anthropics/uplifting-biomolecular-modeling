"""Check that each run used the kernels its mode expects."""

from __future__ import annotations

import os
import re
import shutil
from typing import Dict, List, Optional, Sequence, Tuple

from opt_core.mem import peak as _peak

from . import modes as _modes, settings as _settings, stock_pred
from .inprocess import kernels_probe as _probe
from .report import line as _line
from .stack import pins

EXIT_KERNELS = _probe.EXIT_REFUSED  # Exit code when the kernel check stops a run.
ENV_EXPECT = _probe.ENV_EXPECT
PROBE_FILE = os.path.abspath(_probe.__file__)
PROBE_RX = re.compile(r"\[af3-jax-opt\] KERNELS-PROBE (?P<kv>.*)$")
CENSUS_RX = re.compile(r"\[af3-jax-opt\] KERNELS-CENSUS (?P<kv>.*)$")
REFUSED_RX = re.compile(r"\[af3-jax-opt\] KERNELS REFUSED in pid")
# Upstream fallback messages to look for in the run's output.
TRAPS = {
    "cpu_auto_downgrade": re.compile(r"Setting --flash_attention_implementation=xla, required for"),
    "glu_fallback": re.compile(r"Failed to run implementation"),
    "autotune_failed": re.compile(r"Failed to autotune for op"),
}
KERNELS_RX = re.compile(
    r"\[af3-jax-opt\] KERNELS route=(?P<route>\S+) mode=(?P<mode>\S+) flash_impl=(?P<flash_impl>\S+) pair_attn=(?P<pair_attn>\S+) "
    r"trimul=(?P<trimul>\S+) glu_impl=(?P<glu_impl>\S+) xla_flags=(?P<xla_flags>\S+) requested=(?P<requested>\S+) .*probe=(?P<probe>\S+) verdict=(?P<verdict>\S+)"
)
# Maps each call site to (optimization, implementation) pairs, highest priority first.
SITE_BY_LEVER = {
    "pair_attn": (("FPF_TRIATT", "fpf"), ("ATTNCFG", "attncfg")),
    "trimul": (("FPF_TRIMUL", "fpf"), ("GLUT", "glut")),
}
STOCK_SITE = {"pair_attn": "tokamax", "trimul": "stock"}
# Values of upstream's --flash_attention_implementation enum (run_alphafold.py:391).
FLASH_IMPLS = ("triton", "cudnn", "xla")
GLU_HEAD = "triton"  # GLU implementation that tokamax tries first on a Triton-capable GPU.


def route_name(mode: str, n_gpu: int = 1) -> str:
    """Return a label for the mode and GPU count, such as `big_x2`."""
    if mode == "off":
        return "stock"
    return f"{mode}_x{int(n_gpu)}" if int(n_gpu or 1) > 1 else mode


def site_owner(site: str, levers: List[str]) -> str:
    for lever, word in SITE_BY_LEVER[site]:
        if lever in levers:
            return word
    return STOCK_SITE[site]


def expected(mode: str, levers: List[str], requested_impl: str) -> Dict[str, str]:
    """Return the kernels expected for the given optimizations and flash implementation."""
    levers = list(levers or [])
    if mode == "off" and levers:
        raise ValueError(f"mode off can't use optimizations (got {levers})")
    pair = site_owner("pair_attn", levers)
    # On GPUs without Triton, upstream needs XLA attention and uses XLA's GLU.
    glu = {} if (mode, requested_impl) == ("off", "xla") else {"glu_head": GLU_HEAD}
    return {
        "flag": requested_impl,
        "dpa_site": "attncfg" if pair == "attncfg" else "tokamax",
        "triatt_site": "fpf" if pair == "fpf" else "stock",
        "trimul_site": site_owner("trimul", levers),
        **glu,
        "backend": "gpu",
        "attn_supported": "1",
        "attn_class": "present",
    }


def lever_impls(levers: List[str], lines: Sequence[str] = ()) -> Dict[str, Tuple[str, ...]]:
    """Return the tokamax attention implementations that the DATTN optimization reported using."""
    out: Dict[str, Tuple[str, ...]] = {}
    if "DATTN" in (levers or []):
        from .inprocess import dattn as _dattn

        rec = _dattn.scan(lines)
        out["DATTN"] = tuple(_dattn.census_impls(rec["rows"])) if rec else ()
    return out


def expect_env(exp: Dict[str, str]) -> Dict[str, str]:
    return {ENV_EXPECT: ";".join(f"{k}={v}" for k, v in exp.items())}


def arm(env: dict, hook_dir: str, exp: Dict[str, str], more_code: str = "") -> dict:
    """Install the kernel probe in `hook_dir` and set the expected kernels in `env`.

    Python imports only one sitecustomize, so the probe shares it with the peak-memory hook.
    """
    dst = os.path.join(hook_dir, "kernels_probe.py")
    shutil.copyfile(PROBE_FILE, dst)
    from .stack import sha256_file

    sha = sha256_file(dst)
    with open(os.path.join(hook_dir, "sitecustomize.py"), "w", encoding="utf-8") as fh:
        fh.write(_peak.SITECUSTOMIZE + SITECUSTOMIZE_TAIL + more_code)
    if more_code:  # Another sitecustomize on the path must not hide this one.
        env["PYTHONPATH"] = hook_dir + os.pathsep + env["PYTHONPATH"]
    env.update(expect_env(exp))
    return {"dir": hook_dir, "probe_py": dst, "sha256": sha, "expect": dict(exp)}


SITECUSTOMIZE_TAIL = (
    "# Starts the kernel check if OPT_KERNELS_EXPECT is set.\n"
    "try:\n"
    " import kernels_probe; kernels_probe.boot('sitecustomize')\n"
    "except Exception as _e:\n"
    " import sys as _s; _s.stderr.write('[af3-jax-opt] KERNELS-PROBE REFUSED: loader: %r; the kernels cannot be "
    "checked\\n' % (_e,))\n"
    "# This file hides any sitecustomize later on the path, so run that too.\n"
    "import importlib.machinery as _m, importlib.util as _u, os as _o, sys as _s\n"
    "if _spec := _m.PathFinder.find_spec('sitecustomize', [_p for _p in _s.path if _p != "
    "_o.path.dirname(__file__)]):\n"
    " _s.modules['sitecustomize'] = _next = _u.module_from_spec(_spec); _spec.loader.exec_module(_next)\n"
)


def parse_kv(text: str) -> Dict[str, str]:
    out = {}
    for tok in text.strip().split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


def is_kernels_line(ln: str) -> bool:
    """Return whether `scan` or `lever_impls` reads this log line."""
    from .inprocess import dattn as _dattn

    return bool(
        PROBE_RX.search(ln)
        or CENSUS_RX.search(ln)
        or REFUSED_RX.search(ln)
        or _dattn.LINE_RX.search(ln)
        or any(rx.search(ln) for rx in TRAPS.values())
    )


def scan(lines: List[str]) -> dict:
    """Collect probe, call-count, rejection and fallback lines from a run's log."""
    probe, n_probe, refused = None, 0, False
    census = {"dpa": {}, "glu": {}, "lines": 0}
    traps = {k: [] for k in TRAPS}
    for ln in lines:
        m = PROBE_RX.search(ln)
        if m:
            n_probe += 1
            if probe is None:
                probe = parse_kv(m.group("kv"))
            continue
        m = CENSUS_RX.search(ln)
        if m:
            kv = parse_kv(m.group("kv"))
            census["lines"] += 1
            for key, field in (("dpa", "dpa_calls"), ("glu", "glu_calls")):
                for tok in (kv.get(field) or "none").split(","):
                    if ":" in tok and tok != "none":
                        impl, n = tok.rsplit(":", 1)
                        try:
                            census[key][impl] = census[key].get(impl, 0) + int(n)
                        except ValueError:
                            census[key][impl] = census[key].get(impl, 0)
            continue
        if REFUSED_RX.search(ln):
            refused = True
            continue
        for name, rx in TRAPS.items():
            if rx.search(ln):
                traps[name].append(ln.strip())
    return {"probe": probe, "probes": n_probe, "census": census, "traps": traps, "refused_inprocess": refused}


def _flash_word(probe: Optional[dict], traps: dict) -> str:
    if traps.get("cpu_auto_downgrade"):
        return "fallback:cpu-auto-downgrade"
    if not probe:
        return "unread:no_probe_line"
    flag, cls, ver = probe.get("flag", "unread"), probe.get("attn_class", "unread"), probe.get("tokamax", "?")
    if cls == "absent":
        return f"absent:{flag}"
    if probe.get("attn_supported") != "1":
        return f"fallback:{flag}-unsupported"
    return f"engaged:{flag}@tokamax{ver}"


def _glu_word(probe: Optional[dict], traps: dict) -> str:
    if not probe:
        return "unread:no_probe_line"
    head, ver = probe.get("glu_head", "unread"), probe.get("tokamax", "?")
    n_fb = len(traps.get("glu_fallback") or [])
    if n_fb:
        chain = (probe.get("glu_chain") or "").split(",")
        nxt = chain[1] if len(chain) > 1 else "?"
        return f"fallback:{nxt}:{n_fb}"
    if head.startswith("unread") or head == "none":
        return f"unread:{head}"
    return f"engaged:{head}@tokamax{ver}"


def _xla_word(env: dict, caller_environ: Optional[dict] = None) -> str:
    want = (pins().get("image", {}).get("env", {}) or {}).get("XLA_FLAGS")
    got = env.get("XLA_FLAGS")
    if got is None:
        return "unset"
    enc = got.replace(" ", "|")
    if got == want:
        return "upstream"
    if caller_environ is not None and caller_environ.get("XLA_FLAGS") == got:
        return f"caller:{enc}"
    return f"other:{enc}"


def _pair_word(probe: Optional[dict]) -> str:
    if not probe:
        return "unread"
    d, t = probe.get("dpa_site", "unread"), probe.get("triatt_site", "unread")
    if t == "fpf":
        return "fpf"
    if d == "attncfg":
        return "attncfg"
    if d == "tokamax" and t == "stock":
        return "tokamax"
    return f"other:{d}/{t}"


def refusal(
    exp: Dict[str, str], sc: dict, rc: Optional[int] = None, lever_impls: Optional[Dict[str, Sequence[str]]] = None
) -> List[str]:
    """Return the reasons the kernel check failed, or [] if it passed."""
    probe, traps, census = sc["probe"], sc["traps"], sc["census"]
    reasons: List[str] = []
    if probe is None:
        reasons.append(
            "no KERNELS-PROBE line: can't tell which kernels ran, because the check didn't load or no "
            "tokamax kernel was called"
        )
    else:
        reasons += _probe.verdict(probe, exp)
    for name, hits in traps.items():
        if hits and name != "autotune_failed":
            reasons.append(f"{name}: {len(hits)} event(s): {hits[0][:160]}")
    allowed = {exp.get("flag")} | {w for ws in (lever_impls or {}).values() for w in ws}
    for impl in census["dpa"]:
        if impl in allowed or (
            impl.startswith("obj:PallasTritonFlashAttention")
            and exp.get("dpa_site") == "attncfg"
            and exp.get("flag") == "triton"
        ):
            continue
        reasons.append(
            f"dpa_calls: {census['dpa'][impl]} attention call(s) used "
            f"implementation={impl}, but expected {exp.get('flag')}"
        )
    for impl in census["glu"]:
        if impl not in ("None", exp.get("glu_head")):
            reasons.append(f"glu_calls: {census['glu'][impl]} GLU call(s) used implementation={impl}")
    if sc.get("refused_inprocess") and not reasons:
        reasons.append(f"the kernel check stopped the run (rc {rc})")
    return reasons


def account(
    *,
    mode: str,
    n_gpu: int,
    levers: List[str],
    argv: List[str],
    env: dict,
    lines: List[str],
    rc: Optional[int] = None,
    requested_source: Optional[str] = None,
    caller_environ: Optional[dict] = None,
    tree: Optional[str] = None,
) -> dict:
    """Build the KERNELS line and result for one run."""
    req = stock_pred.effective_flash_impl(argv, tree)
    exp = expected(mode, levers, req["impl"])
    if _settings.on_cpu(argv):
        exp = {name: value for name, value in exp.items() if name not in ("backend", "attn_supported")}
    sc = scan(lines)
    probe = sc["probe"]
    pinned = next((k for k in sc["census"]["dpa"] if k.startswith("obj:PallasTritonFlashAttention")), None)
    flash = _flash_word(probe, sc["traps"])
    if flash.startswith("engaged:") and exp["dpa_site"] == "attncfg" and probe and probe.get("dpa_site") == "attncfg":
        flash += ":pinned" + (pinned[len("obj:PallasTritonFlashAttention") :] if pinned else "")
    reasons = refusal(exp, sc, rc, lever_impls=lever_impls(levers, lines))
    fmt = lambda d: ",".join(f"{k}:{v}" for k, v in sorted(d.items())) or "none"
    words = {
        "route": route_name(mode, n_gpu),
        "mode": mode,
        "flash_impl": flash,
        "pair_attn": _pair_word(probe),
        "trimul": (probe or {}).get("trimul_site", "unread"),
        "glu_impl": _glu_word(probe, sc["traps"]),
        "xla_flags": _xla_word(env, caller_environ),
        "requested": f"{req['impl']}:{requested_source or req['source']}",
        "tokamax": (probe or {}).get("tokamax", "unread"),
        "device": (probe or {}).get("device", "unread"),
        "cc": (probe or {}).get("cc", "unread"),
        "autotune": f"failed:{len(sc['traps']['autotune_failed'])}" if sc["traps"]["autotune_failed"] else "ok",
        "dpa_calls": fmt(sc["census"]["dpa"]),
        "glu_calls": fmt(sc["census"]["glu"]),
        "probe": "missing"
        if probe is None
        else ("refused" if (probe.get("verdict", "ok") != "ok" or sc["refused_inprocess"]) else "ok"),
        "verdict": ("REFUSED:" + "|".join(r.split(":")[0].replace(" ", "_") for r in reasons)) if reasons else "ok",
    }
    return {
        "route": words["route"],
        "mode": mode,
        "requested": req,
        "expected": exp,
        "scan": sc,
        "words": words,
        "reasons": reasons,
        "ok": not reasons,
        "line": _line("KERNELS", **words),
    }


def kernels_line(acc: dict) -> str:
    return acc["line"]


def done_reason(acc: dict) -> Optional[str]:
    return None if acc["ok"] else f"kernels_refused:{acc['route']}: " + " | ".join(acc["reasons"])
