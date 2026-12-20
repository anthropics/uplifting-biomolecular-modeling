"""Patch Boltz-2's diffusion sampler with the optimizations in bz_sampler*.py.

Each optimization is enabled by an environment variable that `apply()` reads. BOLTZ_SAMPLER_ROLLOUT
and BOLTZ_GRAPH_DIFFUSION both replace AtomDiffusion.sample, so they can't be combined.
"""

import importlib.util
import os
import sys
from typing import Any, Dict, List, Optional

TAG = "boltz2-opt"
NAME = "sampler"
BUNDLE = "forward/sampler/src"  # Directory of bz_sampler*.py, relative to opt/.
FILES = (f"{BUNDLE}/bz_sampler.py", f"{BUNDLE}/bz_sampler_dit.py")
SWITCH_ROLLOUT = "BOLTZ_SAMPLER_ROLLOUT"  # graph | eager
SWITCH_ALIGN = "BOLTZ_SAMPLER_ALIGN"  # jacobi64 or aligncap. Unset uses upstream's SVD.
SWITCH_DIT = "BOLTZ_SAMPLER_DIT"  # Comma-separated options for the fused transformer step.
SWITCH_MAX_TOKENS = "BOLTZ_SAMPLER_MAX_TOKENS"  # Token limit for the rollout. Larger inputs use upstream's loop.
GRAPH_PATCH_SWITCH = "BOLTZ_GRAPH_DIFFUSION"
LEVERS = ("rollout", "align_jacobi64", "align_aligncap", "dit_fused")
# Reasons a sample() call may fall back to upstream without failing `verdict()`.
EXPECTED_SCOPE = ("steering", "guidance_contact_constraints", "guidance_template_force", "above_max_tokens")
_STATE: Dict[str, Any] = {"mod": None, "applied": [], "words": {}, "refused": None, "levers": {}}


def _load():
    """Import bz_sampler from the kit's `BUNDLE` directory and cache it."""
    if _STATE["mod"] is not None:
        return _STATE["mod"]
    from . import stack

    src = stack.kit_path(BUNDLE)
    path = os.path.join(src, "bz_sampler.py")
    if not os.path.isfile(path):
        raise RuntimeError(f"{NAME}: kit file not found: {path}")
    spec = importlib.util.spec_from_file_location("bz_sampler", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["bz_sampler"] = mod
    spec.loader.exec_module(mod)
    _STATE["mod"] = mod
    return mod


def words(environ=None) -> Dict[str, str]:
    env = os.environ if environ is None else environ
    return {
        k: env.get(k, "").strip().lower()
        for k in (SWITCH_ROLLOUT, SWITCH_ALIGN, SWITCH_DIT, SWITCH_MAX_TOKENS)
        if env.get(k, "").strip()
    }


def requested(environ=None) -> bool:
    # The token limit alone enables nothing.
    return bool({k: v for k, v in words(environ).items() if k != SWITCH_MAX_TOKENS})


def apply(spec: Optional[dict] = None) -> List[str]:
    """Install the requested optimizations and return their names.

    Raises RuntimeError if a setting is rejected.
    """
    if _STATE["applied"]:
        return list(_STATE["applied"])
    w = words() if spec is None else dict(spec)
    _STATE["words"] = w
    if not w:
        return []
    if os.environ.get(GRAPH_PATCH_SWITCH, "").strip().lower() not in ("", "0", "off") and w.get(SWITCH_ROLLOUT):
        raise RuntimeError(
            f"{NAME}: {SWITCH_ROLLOUT}={w[SWITCH_ROLLOUT]} cannot be combined with "
            f"{GRAPH_PATCH_SWITCH}={os.environ.get(GRAPH_PATCH_SWITCH)}. Set only one of them."
        )
    mod = _load()
    rollout = w.get(SWITCH_ROLLOUT, "off")
    kabsch = w.get(SWITCH_ALIGN, "gesvd") or "gesvd"
    acmod = None
    if kabsch == "aligncap":  # Prefer an importable aligncap module, else load the kit's copy.
        try:
            import aligncap as acmod
        except ImportError:
            f = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "forward", "exact_speedups", "aligncap.py"
            )
            if not os.path.isfile(f):
                raise RuntimeError(
                    f"[{TAG}] {SWITCH_ALIGN}=aligncap is not supported: opt/forward/exact_speedups/aligncap.py not found in "
                    "this checkout and no aligncap module is installed"
                )
            spec = importlib.util.spec_from_file_location("aligncap", f)
            acmod = importlib.util.module_from_spec(spec)
            sys.modules["aligncap"] = acmod
            spec.loader.exec_module(acmod)
    dit = [x for x in (w.get(SWITCH_DIT, "") or "").split(",") if x.strip()]
    mt = (w.get(SWITCH_MAX_TOKENS) or "").strip()
    max_tokens = int(mt) if mt.isdigit() else 0
    installed = mod.install(
        rollout=rollout, kabsch=kabsch, dit=dit or None, aligncap_module=acmod, max_tokens=max_tokens
    )
    applied = []
    levers = {}
    if rollout in ("graph", "eager"):
        applied.append("rollout")
        levers["rollout"] = {
            "state": "on",
            "word": rollout,
            "div_recipe": mod.STATS.get("div_recipe"),
            "max_tokens": max_tokens or None,
        }
    else:
        levers["rollout"] = {"state": "off", "reason": "word_absent"}
    if kabsch in ("jacobi64", "device"):
        applied.append("align_jacobi64")
        levers["align_jacobi64"] = {"state": "on", "word": kabsch}
    else:
        levers["align_jacobi64"] = {"state": "off", "reason": "word_absent" if kabsch == "gesvd" else f"word={kabsch}"}
    if kabsch == "aligncap":
        applied.append("align_aligncap")
        levers["align_aligncap"] = {"state": "on", "word": kabsch}
    else:
        levers["align_aligncap"] = {"state": "off", "reason": "word_absent" if kabsch == "gesvd" else f"word={kabsch}"}
    if dit:
        applied.append("dit_fused")
        levers["dit_fused"] = {"state": "on", "word": ",".join(dit)}
    else:
        levers["dit_fused"] = {"state": "off", "reason": "word_absent"}
    _STATE.update(applied=applied, levers=levers)
    sys.stderr.write(f"[{TAG}] {NAME}: installed {installed} (div_recipe={mod.STATS.get('div_recipe')})\n")
    return list(applied)


def verdict() -> Dict[str, Any]:
    """Check that the installed optimizations ran without unexpected fallbacks."""
    mod = _STATE["mod"]
    if mod is None or not _STATE["applied"]:
        return {"ok": False, "idle": False, "reason": "not applied"}
    st = mod.STATS
    bad_scope = {k: n for k, n in (st.get("scope") or {}).items() if k not in EXPECTED_SCOPE}
    if bad_scope:
        return {"ok": False, "idle": False, "reason": "scope:" + ",".join(f"{k}={n}" for k, n in bad_scope.items())}
    if st.get("capture_failed"):
        return {"ok": False, "idle": False, "reason": f"capture_failed={st['capture_failed']}"}
    if "dit_fused" in _STATE["applied"]:
        ds = (mod.report().get("dit") or {}).get("stats") or {}
        bad = {k: n for k, n in (ds.get("scope") or {}).items()}
        if bad:
            return {"ok": False, "idle": False, "reason": "dit_scope:" + ",".join(f"{k}={n}" for k, n in bad.items())}
        if (st.get("samples", 0) > 0 or st.get("calls", 0) > 0) and ds.get("served", 0) == 0:
            return {"ok": False, "idle": False, "reason": "dit_fused installed but served no token-transformer call"}
    if "rollout" in _STATE["applied"] and st.get("calls", 0) > 0 and st.get("samples", 0) == 0 and not st.get("scope"):
        return {"ok": False, "idle": False, "reason": "calls reached the rollout optimization but none was sampled"}
    if st.get("calls", 0) == 0:
        return {
            "ok": True,
            "idle": True,
            "reason": "idle: no AtomDiffusion.sample call reached the rollout optimization (nothing predicted)",
        }
    return {"ok": True, "idle": False, "reason": None}


def line() -> str:
    mod = _STATE["mod"]
    st = mod.STATS if mod is not None else {}
    lv = _STATE["levers"]
    parts = [f"[{TAG}] LEVER name=rollout state={lv.get('rollout', {}).get('state', 'off')}"]
    if lv.get("rollout", {}).get("state") == "on":
        cs = st.get("capture_s") or []
        parts.append(
            f"word={lv['rollout']['word']} calls={st.get('calls', 0)} samples={st.get('samples', 0)} "
            f"replays={st.get('replays', 0)} captures={st.get('captures', 0)} capture_s_total={round(sum(cs), 3)} "
            f"capture_s_max={max(cs) if cs else 0} capture_failed={st.get('capture_failed', 0)} "
            f"kabsch={st.get('kabsch')} div_recipe={st.get('div_recipe')} predraw={st.get('predraw') or '-'} "
            f"scope={','.join(f'{k}:{n}' for k, n in (st.get('scope') or {}).items()) or '-'} "
            f"guard_prints={st.get('guard_prints', 0)} max_tokens={lv['rollout'].get('max_tokens') or '-'} "
            f"token_gated={st.get('token_gated', 0)}"
        )
    else:
        parts.append(f"reason={lv.get('rollout', {}).get('reason', '-')}")
    dit = ((mod.report() or {}).get("dit") or {}) if mod is not None else {}
    ds = dit.get("stats") or {}
    parts.append(f"| LEVER name=dit_fused state={lv.get('dit_fused', {}).get('state', 'off')}")
    if lv.get("dit_fused", {}).get("state") == "on":
        parts.append(
            f"word={lv['dit_fused']['word']} gemm={ds.get('gemm')} attn={ds.get('attn')} layers={ds.get('layers')} "
            f"launches_per_layer={ds.get('launches_per_layer')} calls={ds.get('calls', 0)} "
            f"served={ds.get('served', 0)} "
            f"scope={','.join(f'{k}:{n}' for k, n in (ds.get('scope') or {}).items()) or '-'} "
            f"packs={ds.get('packs', 0)} pack_gib_last={ds.get('pack_gib')} weights_mib={ds.get('weights_mib')} "
            f"weights={ds.get('weights') or 'resident'} weights_builds={ds.get('weights_builds', '-')} "
            f"host={'rollout' if lv.get('rollout', {}).get('state') == 'on' else 'eager'} "
            f"out_dtype_probe={ds.get('out_dtype_probe')} mask_fold={ds.get('mask_fold')}"
        )
    parts.append(
        f"| LEVER name=align_jacobi64 state={lv.get('align_jacobi64', {}).get('state', 'off')} | LEVER "
        f"name=align_aligncap state={lv.get('align_aligncap', {}).get('state', 'off')}"
    )
    return " ".join(parts)


def report() -> Dict[str, Any]:
    mod = _STATE["mod"]
    rep = mod.report() if mod is not None else None
    return {
        "applied": list(_STATE["applied"]),
        "levers": dict(_STATE["levers"]),
        "words": dict(_STATE["words"]),
        "line": line(),
        "gate": verdict(),
        "patched": (["AtomDiffusion.sample"] if "rollout" in _STATE["applied"] else []),
        "module": rep,
    }
