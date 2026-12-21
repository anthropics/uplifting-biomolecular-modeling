"""Locate the kit, checkout and weights, check them, and verify which optimizations ran.

Paths come from AF2IG_OPT_HOME, AF2IG_OPT_KIT, AF2IG_DIR and AF2_PARAMS. Unpinned weights are
reported but do not block a run.
"""

from __future__ import annotations

import importlib.metadata as _md
import importlib.util
import json
import os
import subprocess
import sys
from typing import Dict, List, Optional

from opt_core import home as _core_home
from opt_core.gates import row_of_cuda_0

from . import ActivationError, __version__, flash_attn, fused_trimul, modes, opm, registry, triattn

ENV_HOME, ENV_KIT, ENV_FORCE, ENV_TARGET_GPU = (
    "AF2IG_OPT_HOME",
    "AF2IG_OPT_KIT",
    "AF2IG_OPT_FORCE",
    "MODEL_OPT_TARGET_GPU",
)
ENV_CACHE = "AF2IG_OPT_CACHE_DIR"  # Cache root for weight checksums.
ENV_AF2IG_DIR, ENV_AF2_PARAMS = "AF2IG_DIR", "AF2_PARAMS"
PACKAGE_ENV = (modes.ENV, ENV_HOME, ENV_KIT, ENV_FORCE, ENV_CACHE)
# Settings forwarded to the driver subprocess in `fast` and `big` modes.
LEVER_WORDS = (modes.ENV + "_TRIATTN_CORE_DTYPE",)
# Any other AF2IG_OPT* variable is a usage error, so typos are not ignored.
DECLARED_ENV = PACKAGE_ENV + (modes.ENV_JIT_ROOT, modes.ENV_TRIMUL, modes.ENV_TMPL, modes.ENV_TIER) + LEVER_WORDS


def lever_words_env(environ: Optional[dict] = None) -> dict:
    """Return the optimization settings in `environ` to forward to the driver."""
    environ = os.environ if environ is None else environ
    return {k: str(environ[k]) for k in LEVER_WORDS if str(environ.get(k) or "").strip()}


def undeclared_env(environ: Optional[dict] = None) -> List[str]:
    environ = os.environ if environ is None else environ
    return sorted(k for k in environ if k.startswith(modes.ENV) and k not in DECLARED_ENV)


KIT_RELPATH = os.path.join("opt", "forward", "af2ig_kit")
DRIVER = "predict_pdb.py"
UPSTREAM_DISTS = ("jax", "jaxlib", "jax-cuda12-plugin", "dm-haiku", "tensorflow-cpu", "numpy", "biopython")
_PINS_MOD = None


PYPROJECT_RELPATH = os.path.join("opt", "pyproject.toml")


def tree_home() -> str:
    """Return the directory above `opt/`, unless AF2IG_OPT_HOME or MODEL_OPT overrides it."""
    return _core_home.tree_home(__file__, env_home=ENV_HOME, levels=2)


def core_gate() -> dict:
    """Check the installed opt_core against the kit's pinned version."""
    import io
    from . import TAG
    from ._core_gate import CoreGateRefused, gate

    try:
        f = gate(os.path.dirname(os.path.abspath(__file__)), tag=TAG, stream=io.StringIO())
    except CoreGateRefused as e:
        return {
            "ok": False,
            "bad": [e.line.split("NOT ACTIVE: ", 1)[-1]],
            "forced": False,
            "detail": {"reason": e.reason},
        }
    inst = f["installed"]
    return {
        "ok": True,
        "bad": [],
        "forced": False,
        "detail": {
            "pinned": {k: f["pinned"][k] for k in ("path", "version")},
            "installed": {"version": inst["version"], "root": inst["root"]},
        },
    }


def kit_home() -> str:
    k = os.environ.get(ENV_KIT) or os.path.join(tree_home(), KIT_RELPATH)
    if not os.path.isfile(os.path.join(k, modes.KIT_MANIFEST_RELPATH)):
        raise ActivationError(
            f"kit not found at {k} (no {modes.KIT_MANIFEST_RELPATH}). Set {ENV_KIT}, or run run.sh install"
        )
    return absolute(k)


def absolute(path: str) -> str:
    """Make a path absolute like os.path.abspath, but correct for a `..` after a link.

    Links after the last `..` stay unresolved because the checkout is found by its name.
    """
    head, dots, tail = (path + "/").rpartition("/../")
    return os.path.abspath(os.path.realpath(head + dots) + "/" + tail if dots else path)


def af2ig_dir(environ: Optional[dict] = None) -> str:
    environ = os.environ if environ is None else environ
    d = environ.get(ENV_AF2IG_DIR)
    if not d:
        raise ActivationError(
            f"{ENV_AF2IG_DIR} is not set. Set it to the patched dl_binder_design/af2_initial_guess directory"
        )
    if not os.path.isfile(os.path.join(d, DRIVER)):
        raise ActivationError(f"{ENV_AF2IG_DIR}={d} has no {DRIVER} (run run.sh install first)")
    return absolute(d)


def params_dir(environ: Optional[dict] = None) -> str:
    environ = os.environ if environ is None else environ
    d = environ.get(ENV_AF2_PARAMS)
    if not d:
        raise ActivationError(
            f"{ENV_AF2_PARAMS} is not set. Set it to the directory that contains params/params_model_1_ptm.npz"
        )
    return absolute(d)


def pins_module():
    global _PINS_MOD
    if _PINS_MOD is None:
        p = os.path.join(tree_home(), "stock", "check_pins.py")
        spec = importlib.util.spec_from_file_location("af2ig_check_pins", p)
        if spec is None or spec.loader is None:
            raise ActivationError(f"stock/check_pins.py not found at {p}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _PINS_MOD = mod
    return _PINS_MOD


def pins() -> dict:
    return pins_module().read_pins()


def forced(environ: Optional[dict] = None) -> bool:
    environ = os.environ if environ is None else environ
    return (environ.get(ENV_FORCE) or "").strip() == "1"


def pins_gate(gpu: bool = True) -> dict:
    """Check installed distributions against the pins.

    A missing required distribution fails. A version mismatch is reported as drift.
    """
    _, detail = pins_module().check(pins(), gpu=gpu)
    absent = [f"{n}: not installed; want {d['want']}" for n, d in detail.items() if d["required"] and d["have"] is None]
    drift = [
        f"{n}={d['have']} (want {d['want']})"
        for n, d in detail.items()
        if d["required"] and d["have"] is not None and not d["pinned"]
    ]
    return {
        "ok": not absent,
        "bad": absent,
        "drift": drift,
        "forced": bool(absent) and forced(),
        "gpu_required": gpu,
        "detail": detail,
    }


def checkout_gate(environ: Optional[dict] = None, kit: Optional[str] = None) -> dict:
    """Check the checkout against the pins and the kit's patched files.

    Pass `kit` so that an overridden AF2IG_OPT_KIT is honored.
    """
    try:
        d = af2ig_dir(environ)
    except ActivationError as e:
        return {"ok": False, "bad": [str(e)], "forced": False, "dir": None, "n": 0}
    bad, n = pins_module().check_checkout(pins(), os.path.dirname(d), kit_dir=kit)
    return {"ok": not bad, "bad": bad, "forced": bool(bad) and forced(environ), "dir": d, "n": n}


def cache_dir(environ: Optional[dict] = None) -> str:
    environ = os.environ if environ is None else environ
    d = environ.get(ENV_CACHE) or os.path.join(
        environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"), "af2ig_opt"
    )
    return os.path.abspath(d)


def weights_gate(environ: Optional[dict] = None, refresh: bool = False) -> dict:
    """Check the parameter file's SHA-256 against the pinned checksum.

    Hashes are cached on disk. `refresh=True` rehashes the file and rewrites its cache entry.
    """
    try:
        d = params_dir(environ)
    except ActivationError as e:
        return {"ok": False, "bad": [str(e)], "forced": False, "dir": None, "file": None}
    from . import digest_memo

    memo_dir = cache_dir(environ)
    memo_note = []

    def _digest(path):
        try:
            return digest_memo.digest(path, memo_dir, refresh=refresh)
        except OSError as e:  # If the hash cache is unusable, hash the file directly.
            memo_note.append(
                f"cannot use the checksum cache at {memo_dir} ({type(e).__name__}: {e}), so the "
                "weights were hashed again"
            )
            return digest_memo.sha256_file(os.path.realpath(path)), None

    # Unpinned weights are reported but allowed. Missing weights fail.
    v = pins_module().weights_verdict(pins(), d, digest=_digest)
    bad = [v["reason"]] if v["reason"] else []
    return {
        "ok": not bad,
        "bad": bad,
        "forced": bool(bad) and forced(environ),
        "dir": d,
        "file": v["file"],
        "name": v["name"],
        "sha256": v["sha256"],
        "pinned": v["pinned"] if v["present"] else None,
        "pin": v.get("pin"),
        "cached_utc": v.get("cached_utc"),
        "memo": os.path.join(memo_dir, digest_memo.MEMO_NAME),
        "refreshed": bool(refresh),
        "memo_note": "; ".join(memo_note) or None,
    }


def upstream_versions() -> dict:
    out = {}
    for name in UPSTREAM_DISTS:
        try:
            out[name] = _md.version(name)
        except _md.PackageNotFoundError:
            out[name] = None
    return out


def gpu_probe() -> dict:
    """Return the name, memory and compute capability of CUDA device 0 from nvidia-smi."""
    for query in ("name,memory.total,compute_cap", "name,memory.total"):
        try:
            r = subprocess.run(
                ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=120,
            )
            line = row_of_cuda_0(r.stdout.strip().splitlines() or [""])
            if r.returncode == 0 and line:
                parts = [p.strip() for p in line.split(",")]
                return {
                    "name": parts[0],
                    "memory": parts[1] if len(parts) > 1 else None,
                    "cc": parts[2] if len(parts) > 2 and parts[2][:1].isdigit() else None,
                    "present": True,
                }
        except (OSError, subprocess.SubprocessError):
            pass
    return {"name": None, "memory": None, "cc": None, "present": False}


FUSED_PALLAS_KINDS = (("attn", modes.FLAG_FUSED), ("trimul", modes.FLAG_FTRIMUL))


def tiles_gate(res: "modes.Resolution", gpu: dict, environ: Optional[dict] = None) -> dict:
    """Check that opt_core has float32 Pallas tile configs for this GPU.

    Without them, the fused triangle attention and multiplication optimizations are skipped rather
    than failing the mode.
    """
    kinds = [k for k, flag in FUSED_PALLAS_KINDS if flag in res.flags]
    cc = gpu.get("cc")
    if not kinds or not cc:
        return {"ok": True, "bad": [], "forced": False, "quiet_ok": True, "cc": cc, "checked": [], "tiles": None}
    from opt_core.kernels import fpf_pallas_serve as S

    bad, tiles = [], None
    try:
        cc_, _, own = S.tables_for(cc)
        tiles = S.tiles_label(cc_, own)
        for kind in kinds:
            (S.attn_cfg if kind == "attn" else S.trimul_cfg)(0, cc=cc, dtype=S.F32_DTYPE)
    except S.Refusal as r:
        bad.append(str(r))
    return {
        "ok": not bad,
        "bad": bad,
        "forced": False,
        "quiet_ok": True,
        "cc": cc,
        "checked": kinds,
        "tiles": tiles,
        "levers": [lv for lv in (registry.L10, registry.L11) if lv in res.levers],
    }


def producer_gate(res: "modes.Resolution") -> dict:
    """Check that the opt_core modules for chunked triangle multiplication are importable."""
    from . import pairstack

    trimul = (
        (registry.TRIMUL in res.levers)
        and pairstack.parse_trimul(res.flags[res.flags.index(modes.FLAG_TRIMUL) + 1])
        or None
    )
    need = pairstack.producers(trimul)
    missing = [n for n in need if not _importable(n)]
    return {"ok": not missing, "bad": [f"producer_missing:{n}" for n in missing], "forced": False, "checked": need}


def _importable(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def target_gpu_note(gpu: dict, environ: Optional[dict] = None) -> Optional[str]:
    environ = os.environ if environ is None else environ
    target = (environ.get(ENV_TARGET_GPU) or "").strip()
    if not target:
        return None
    name = gpu.get("name") or ""
    if target.lower() not in name.lower():
        return f"{ENV_TARGET_GPU}={target} does not match the detected GPU ({name or 'none'}). Continuing anyway"
    return None


def activate(
    mode: str,
    *,
    route: str = "cli",
    dry_run: bool = False,
    strict: bool = False,
    gpu: bool = True,
    environ: Optional[dict] = None,
    precompile: Optional[int] = None,
    det: Optional[int] = None,
) -> dict:
    """Build the activation report for `mode`: its flags and check results.

    With `dry_run`, nothing is activated.
    """
    environ = os.environ if environ is None else environ
    if mode not in modes.MODES:
        raise ValueError(f"unknown mode {mode!r} (expected {'|'.join(modes.MODES)})")
    rep: Dict[str, object] = {
        "active": False,
        "mode": mode,
        "route": route,
        "dry_run": dry_run,
        "package_version": __version__,
        "upstream": upstream_versions(),
        "gpu": gpu_probe(),
        "notes": [],
        "target_gpu": environ.get(ENV_TARGET_GPU) or None,
    }
    l19_word, l19_word_off = "", False
    try:
        kit = kit_home()
    except ActivationError as e:
        rep["reason"] = str(e)
        if dry_run:
            rep["would_refuse"] = rep["reason"]
        if strict:
            raise
        return rep
    rep["kit"] = kit
    checkout = mode in ("fast", "big") and checkout_gate(environ, kit=kit)
    if checkout and (checkout["ok"] or checkout["forced"]) and (edited := pins_module().edited_sources(pins(), checkout["dir"], kit)):
        print(
            f"[af2ig-opt] WARNING: {edited[0]} has been edited. The speed-ups that could ignore the edit are off, so "
            "this run is slower and may need more memory.",
            file=sys.stderr,
            flush=True,
        )
        replacing = ["L8", "L9", "L10", "L11", "L12", "L19"] + ["L18"] * (mode == "fast")
        environ = {
            **environ,
            modes.ENV_LEVERS_OFF: ",".join(modes.levers_off_from(environ) + replacing),
            modes.ENV_TRIMUL: "",
        }
    try:
        # Disable bf16 triangle attention (L19) if the user requests float32.
        l19_word = str(environ.get(registry.L19_ENV) or "").strip().lower()
        l19_word_off = bool(l19_word) and triattn.core_dtype({registry.L19_ENV: l19_word}) == "float32"
        res = modes.resolve(
            mode,
            kit,
            precompile=precompile,
            levers_off=modes.levers_off_from(environ) + ([registry.L19] if l19_word_off else []),
            trimul=modes.trimul_opt_in(environ) if modes.FOLDED.get(mode, mode) == "big" else None,
            tmpl=modes.tmpl_rows(modes.FOLDED.get(mode, mode), environ),
        )
    except ValueError as e:
        rep["reason"] = f"mode {mode}: {e}"
        if dry_run:
            rep["would_refuse"] = rep["reason"]
        if strict:
            raise ActivationError(str(rep["reason"]))
        return rep
    if mode != "off":
        from . import ccache as _ccache

        rep["levers_off"] = list(res.levers_off)
        # This kit has no `compile` optimization, so a request to disable it is only recorded.
        rep["compile"] = registry.COMPILE_STATE
        rep["no_compile"] = registry.COMPILE_WORD in res.levers_off_ignored
        if res.levers_off_ignored:
            unknown = [l for l in res.levers_off_ignored if l not in registry.LEVERS and l != registry.COMPILE_WORD]
            other = [l for l in res.levers_off_ignored if l in registry.LEVERS]
            rep["notes"].append(
                f"{modes.ENV_LEVERS_OFF}: "
                + "; ".join(
                    x
                    for x in (
                        (f"unknown id(s) {','.join(unknown)} ignored" if unknown else ""),
                        (f"{','.join(other)} not used by mode {mode} (ignored)" if other else ""),
                    )
                    if x
                )
            )
        from . import det as _det

        child_xla = (_det.env(det, dict(environ)).get(_det.ENV_XLA) if det else environ.get(_det.ENV_XLA)) or ""
        cc = _ccache.place(
            registry.CCACHE in res.levers,
            environ,
            rep.get("upstream"),
            rep.get("gpu"),
            os.path.join(cache_dir(environ), _ccache.DEFAULT_SUBDIR),
            det_level=det,
            child_xla_flags=child_xla,
        )
        rep["recipe"] = cc.get("recipe")
        # If the compile cache is unavailable, skip it instead of failing.
        if cc["state"] != "on" and registry.CCACHE in res.levers:
            res.levers.remove(registry.CCACHE)
        rep["ccache"] = {k: v for k, v in cc.items() if k != "env"}
        rep["cache_env"] = dict(cc["env"]) if cc["state"] == "on" else {}
        rep["skipped"] = {}
        if cc["state"] == "skipped":
            rep["skipped"][registry.CCACHE] = cc.get("reason")
        if cc.get("note"):
            rep["notes"].append(str(cc["note"]))
        if "L13" in res.levers:
            pdir, why = _ccache.programs_dir(cc, os.path.join(cache_dir(environ), _ccache.DEFAULT_SUBDIR))
            i = res.flags.index(modes.FLAG_PROGRAMS)
            if pdir is None:
                del res.flags[i : i + 2]
                res.levers.remove("L13")
                rep["skipped"]["L13"] = why
                rep["notes"].append(
                    f"compiled models won't be saved ({why}). Set AF2IG_OPT_JIT_ROOT to a private folder"
                )
            else:
                res.flags[i + 1] = pdir
                rep["programs_dir"] = pdir
    rep.update(
        resolution=res,
        line_run=res.describe(),
        levers_planned=list(res.levers),
        precompile=res.precompile,
        subbatch=res.subbatch,
        tmpl_rows=res.tmpl_rows,
        core_dtype=res.core_dtype,
        source=res.source,
    )
    gates = {
        "core": core_gate(),
        "pins": pins_gate(gpu=gpu),
        "checkout": checkout_gate(environ, kit=kit),
        "weights": weights_gate(environ, refresh=dry_run),
    }
    if rep["gpu"].get("cc") and any(flag in res.flags for _, flag in FUSED_PALLAS_KINDS):
        gates["tiles"] = tiles_gate(res, rep["gpu"], environ)
    rep["folded_into"] = getattr(res, "folded_into", None)
    if modes.FOLDED.get(mode, mode) == "big":
        from . import big as _big

        rep["memory_env"] = (
            {}
            if any(map(environ.get, (_big.ENV_MEM_FRACTION, "XLA_CLIENT_MEM_FRACTION")))
            else _big.child_env(res.levers)
        )
        gates["producers"] = producer_gate(res)
    # Set the driver's default dtype for triangle attention.
    rep["l19_env"] = {registry.L19_ENV: registry.L19_WORD} if registry.L19 in res.levers else {}
    if l19_word_off and mode in ("fast", "big"):
        rep["l19_word_off"] = True
        rep["notes"].append(f"{registry.L19_ENV}={l19_word}: attention stays in float32, so L19 is off")
    rep["gates"] = {k: {kk: vv for kk, vv in v.items() if kk != "detail"} for k, v in gates.items()}
    rep["checkout"] = gates["checkout"].get("dir")
    rep["weights"] = gates["weights"].get("file")
    note = target_gpu_note(rep["gpu"], environ)
    if note:
        rep["notes"].append(note)
    drift = gates["pins"].get("drift") or []
    if drift:
        rep["notes"].append(
            "some packages differ from the tested versions: "
            + "; ".join(drift[:6])
            + (f" (+{len(drift) - 6} more)" if len(drift) > 6 else "")
        )
    if gates["weights"].get("memo_note"):
        rep["notes"].append(gates["weights"]["memo_note"])
    refusals, asides = [], {}
    for k, g in gates.items():
        # If a tile or import check fails, skip the affected optimizations and continue.
        if k in ("tiles", "producers") and not g["ok"] and mode != "off":
            why = "; ".join(str(x) for x in g["bad"])
            aside = list(g.get("levers") or ([registry.L10, registry.L11] if k == "tiles" else []))
            if k == "producers":
                aside = [registry.TRIMUL] if registry.TRIMUL in res.levers else []
            for lv in aside:
                flag = modes.FLAG_TRIMUL if lv == registry.TRIMUL else registry.LEVERS[lv].flag.split()[0]
                if flag in res.flags:
                    i = res.flags.index(flag)
                    del res.flags[i : i + (2 if lv == registry.TRIMUL else 1)]
                if lv in res.levers:
                    res.levers.remove(lv)
                rep.setdefault("skipped", {})[lv] = f"cannot_run:{why}" + (
                    f" (compute capability {g.get('cc')})" if k == "tiles" else ""
                )
                asides[lv] = why
            g["aside"] = aside
            continue
            continue
        if not g["ok"] and not g.get("forced"):
            refusals.append(
                f"{k}: "
                + "; ".join(str(x) for x in g["bad"][:3])
                + (f" (+{len(g['bad']) - 3} more)" if len(g["bad"]) > 3 else "")
            )
        elif not g["ok"]:
            rep["notes"].append(
                f"ignoring the failed {k} check because {ENV_FORCE}=1: " + "; ".join(str(x) for x in g["bad"][:3])
            )
    # The bf16 option (L19) requires fused triangle attention (L10).
    if registry.L19 in res.levers and registry.L10 not in res.levers and mode != "off":
        res.levers.remove(registry.L19)
        rep["l19_env"] = {}
        rep.setdefault("skipped", {})[registry.L19] = "cannot_run:needs_L10"
        asides[registry.L19] = "needs L10"
    if asides:
        rep.update(line_run=res.describe(), levers_planned=list(res.levers))
        rep["gates"] = {k: {kk: vv for kk, vv in v.items() if kk != "detail"} for k, v in gates.items()}
        rep["notes"].append(
            "skipping optimizations that cannot run here: " + "; ".join(f"{lv}: {w}" for lv, w in asides.items())
        )
    if refusals:
        rep["would_refuse" if dry_run else "reason"] = "; ".join(refusals)
        if dry_run:
            rep["reason"] = rep["would_refuse"]
        if strict and not dry_run:
            raise ActivationError(str(rep["reason"]))
        return rep
    if mode == "off":
        rep["reason"] = "mode off applies no optimizations"
    else:
        rep["active"] = not dry_run
        rep["applied"] = "argv" if not dry_run else "none"
    return rep


def timer_records(path: str) -> List[dict]:
    """Return the driver's -timers JSON records in order, or [] if there are none."""
    out: List[dict] = []
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if isinstance(r, dict):
                    out.append(r)
    except OSError:
        return []
    return out


# Maps an optimization to (timer record kind, module name, adapter).
FUSED_CENSUS = {
    registry.L10: ("fused_triattn", "TriangleAttention", triattn),
    registry.L11: ("fused_trimul", "TriangleMultiplication", fused_trimul),
    registry.L12: ("opm_reassoc", "OuterProductMean", opm),
}


def _undeclared(record: dict, expected) -> Dict[str, int]:
    """Return counts of fallback reasons not in `expected`, plus kernel error counts."""
    out = {str(k): int(v) for k, v in (record.get("fallback_by") or {}).items() if k not in tuple(expected)}
    out.update({f"error:{k}": int(v) for k, v in (record.get("errors") or {}).items()})
    return out


def _flash_expected() -> tuple:
    """Return the expected fallback reasons for flash attention, or () if unavailable."""
    try:
        return tuple(flash_attn.EXPECTED_FALLBACKS(flash_attn._serve()))
    except RuntimeError:
        return ()


def lost(rep: dict, records: List[dict]) -> List[str]:
    """Return optimizations in `rep["partial"]` whose calls fell back to upstream without errors."""
    levers = {
        "flash_attn": registry.L8,
        "fused_triattn": registry.L10,
        "fused_trimul": registry.L11,
        "opm_reassoc": registry.L12,
    }
    sound = {levers.get(r.get("kind")): r.get("final") and r.get("fallback") and not r.get("errors") for r in records}
    sound[registry.L19] = sound.get(registry.L10)
    return [lever for lever in rep.get("partial") or [] if sound.get(lever)]


def applied(rep: dict, timers_path: str) -> dict:
    """Check each planned optimization against the driver's -timers records.

    Each planned optimization ends up in exactly one of `levers_applied`, `partial` or `superseded`.
    """
    planned = list(rep.get("levers_planned") or [])
    records = timer_records(timers_path)
    source = os.path.basename(timers_path)
    if not records:
        return {
            "levers_applied": [],
            "partial": planned,
            "partial_reasons": {
                lv: f"could not confirm that it ran, because {source} has no records" for lv in planned
            },
            "evidence": {},
            "superseded": {},
            "partial_detection": f"none ({source} has no records)",
        }
    if any(r.get("n_done") == 0 for r in records):  # An earlier run already processed every design.
        return {
            "levers_applied": [],
            "partial": [],
            "partial_reasons": {},
            "evidence": {},
            "superseded": dict.fromkeys(planned, "no design was left to run"),
            "partial_detection": source,
        }
    by_kind: Dict[str, List[dict]] = {}
    for r in records:
        by_kind.setdefault(str(r.get("kind")), []).append(r)
    argv = [str(a) for a in ((by_kind.get("proc_start") or [{}])[0].get("argv") or [])]
    designs = by_kind.get("design") or []
    evidence: Dict[str, str] = {}
    partial: List[str] = []
    reasons: Dict[str, str] = {}
    superseded_by: Dict[str, str] = {}
    for lv in planned:
        lever = registry.LEVERS[lv]
        flag = lever.switch
        if lv == "L13" and flag in argv:
            progs = [r for r in (by_kind.get("program") or []) if r.get("source")]
            store = (by_kind.get("program_store") or [{}])[-1]
            if not progs and not store:
                partial.append(lv)
                reasons[lv] = "the run did not report using the program cache"
                continue
            n_l = sum(1 for r in progs if r.get("source") == "loaded")
            n_t = sum(1 for r in progs if r.get("source") == "traced")
            evidence[lv] = (
                f"argv: {flag}; program records: {len(progs)} signature(s) loaded={n_l} traced={n_t} "
                f"stored={store.get('stored')} load_failed={store.get('load_failed')} "
                f"store_failed={store.get('store_failed')} "
                f"events={','.join(store.get('events') or []) or 'none'} dir={store.get('dir')}"
            )
            continue
        if lv == registry.CCACHE:
            from . import ccache as _ccache

            cc = rep.get("ccache") or {}
            if cc.get("state") != "on":
                partial.append(lv)
                reasons[lv] = f"the compile cache was not set up ({cc.get('reason') or 'no reason recorded'})"
                continue
            evidence[lv] = _ccache.evidence(cc)
            continue
        if lv == registry.L19:
            cens = by_kind.get("fused_triattn") or []
            last = cens[-1] if cens else {}
            bridge = str(last.get("bridge") or "")
            prov = last.get("providers") or {}
            # Count calls regardless of which kernel handled them.
            served_bridge = sum(int(v) for k, v in prov.items()) if isinstance(prov, dict) else 0
            if not cens:
                partial.append(lv)
                reasons[lv] = "the run did not report using fused_triattn"
                continue
            if "+core_bfloat16" not in bridge:
                partial.append(lv)
                reasons[lv] = f"attention ran in float32 instead of bfloat16 (bridge={bridge or 'absent'})"
                continue
            if served_bridge < 1 and int(last.get("served") or 0) >= 1 and prov:
                partial.append(lv)
                reasons[lv] = f"no TriangleAttention calls used a bfloat16 kernel (providers={prov})"
                continue
            rows_ = (
                ",".join(
                    f"{k.split(':', 1)[1]}={v}" for k, v in sorted(prov.items()) if str(k).startswith("triattn_xla:")
                )
                if isinstance(prov, dict)
                else ""
            )
            evidence[lv] = f"fused_triattn census: core=bfloat16 rows={rows_ or 'replayed'} bridge={bridge}"
            continue
        if lv == registry.MEMF:  # The memory pool fraction is set through the environment, not argv.
            seen = ((by_kind.get("proc_start") or [{}])[0].get("env") or {}).get(flag)
            from . import big as _big

            if str(seen) != _big.MEM_FRACTION and rep.get("memory_env") != {}:
                partial.append(lv)
                reasons[lv] = f"proc_start.env.{flag}={seen!r}, not {_big.MEM_FRACTION}"
                continue
            evidence[lv] = f"proc_start.env: {flag}={seen}"
            continue
        preset = lever.in_preset and registry.PRESET_FLAG in argv
        if flag not in argv and not preset:
            partial.append(lv)
            reasons[lv] = f"{flag} did not reach predict_pdb.py"
            continue
        how = f"argv: {registry.PRESET_FLAG} (the driver's preset)" if preset and flag not in argv else f"argv: {flag}"
        if lv == registry.L1 and not by_kind.get("params_on_device"):
            partial.append(lv)
            reasons[lv] = "the run did not report copying the weights to the GPU"
            continue
        if lv == registry.L16:
            ows = by_kind.get("output_writer") or []
            if not ows:
                partial.append(lv)
                reasons[lv] = "the run did not report writing outputs in the background"
                continue
            ow = ows[-1]
            how += "; output_writer record: " + " ".join(
                f"{k}={ow.get(k)}"
                for k in ("impl", "depth", "jobs", "errors", "busy_s", "lag_s", "blocked_s", "max_pending")
            )
        if lv == registry.L15:
            pfs = by_kind.get("prefetch") or []
            if not pfs:
                partial.append(lv)
                reasons[lv] = "the run did not report prefetching inputs"
                continue
            pf = pfs[-1]
            how += "; prefetch record: " + " ".join(
                f"{k}={pf.get(k)}"
                for k in (
                    "impl", "depth", "workers", "offdevice", "queued", "taken", "ready", "waited", "skipped", "errors",
                    "wait_s", "work_s", "overlap_s",
                )
            )
        if lv == registry.L7 and not by_kind.get("precompile_done"):
            partial.append(lv)
            reasons[lv] = "the run did not report precompiling"
            continue
        if lv == registry.L8:  # Counters are cumulative, so the last record covers the whole run.
            cens = by_kind.get("flash_attn") or []
            last = cens[-1] if cens else {}
            served, fallback = int(last.get("served") or 0), int(last.get("fallback") or 0)
            why = ", ".join(f"{k} x{v}" for k, v in sorted((last.get("fallback_by") or {}).items())) or "none"
            if not cens:
                partial.append(lv)
                reasons[lv] = "the run did not report using flash_attn"
                continue
            if served < 1:
                partial.append(lv)
                reasons[lv] = (
                    f"no Attention calls used the optimized code, and {fallback} used the original code ({why})"
                )
                continue
            expected = _flash_expected()
            unexpected = _undeclared(last, expected)
            if unexpected:
                partial.append(lv)
                reasons[lv] = (
                    "some Attention calls failed or unexpectedly used the original code: "
                    f"{unexpected} ({served} optimized"
                    + ("" if expected else "; cannot import opt_core.kernels.pallas_attn_serve")
                    + ")"
                )
                continue
            how += (
                f"; flash_attn census ({len(cens)} record(s)): {served} Attention call(s) traced onto the kernel "
                f"{last.get('impl')} (origin {last.get('origin')}), {fallback} left on the stock ops (reasons: "
                f"{why}); min_tokens={last.get('min_tokens')}; precision={last.get('precision')}"
            )
        if lv in FUSED_CENSUS:
            kind, module, adapter = FUSED_CENSUS[lv]
            cens = by_kind.get(kind) or []
            last = cens[-1] if cens else {}
            served = int(last.get("served") or 0)
            fallback = int(last.get("fallback") or 0)
            why = ", ".join(f"{k} x{v}" for k, v in sorted((last.get("fallback_by") or {}).items())) or "none"
            if not cens:
                partial.append(lv)
                reasons[lv] = f"the run did not report using {kind}"
                continue
            superseded = None  # If enabled, the row-chunked trimul replaces the fused kernel on long inputs.
            if served < 1 and fallback < 1 and lv == registry.L11:
                pcs = by_kind.get("pairstack") or []
                tc = (pcs[-1].get("trimul_chunk") if pcs else None) or {}
                # Also check design lengths, since programs loaded from disk are not retraced.
                if int(tc.get("engaged_traces") or 0) >= 1 or tc and any(r["L"] >= tc["min_residues"] for r in designs):
                    superseded = tc
            if superseded is not None:
                superseded_by[lv] = (
                    f"superseded_by:{registry.TRIMUL} — 0 {module} calls reached the fused block, "
                    f"{int(superseded.get('engaged_traces') or 0)} trace(s) ran the row-chunked body "
                    f"(rows={superseded.get('rows')} min_residues={superseded.get('min_residues')}); the block serves "
                    f"compiled lengths below the floor ({kind} census, {len(cens)} record(s))"
                )
                continue
            if served < 1:
                partial.append(lv)
                reasons[lv] = (
                    f"no {module} calls used the optimized code, and {fallback} used the original code ({why})"
                )
                continue
            unexpected = _undeclared(last, adapter.EXPECTED_FALLBACKS)
            if unexpected:
                partial.append(lv)
                reasons[lv] = (
                    f"some {module} calls failed or unexpectedly used the original code: "
                    f"{unexpected} ({served} optimized)"
                )
                continue
            how += (
                f"; {kind} census ({len(cens)} record(s)): {served} {module} call(s) traced onto the block "
                f"{last.get('impl')} (origin {last.get('origin')}), {fallback} left on the stock body (reasons: "
                f"{why}); precision={last.get('precision')}"
                + (f"; tiles={last.get('tiles')}" if last.get("tiles") is not None else "")
            )
        if lv == registry.L18:
            recs = by_kind.get("tmpl_pointwise_sub") or []
            want = rep.get("tmpl_rows")
            vals = sorted({int(r.get("value") or 0) for r in recs})
            if not recs:
                partial.append(lv)
                reasons[lv] = "the run did not report setting the template sub-batch size"
                continue
            if want and vals != [int(want)]:
                partial.append(lv)
                reasons[lv] = f"the template sub-batch size was {vals}, expected {want}"
                continue
            how += (
                f"; tmpl_pointwise_sub record: rows={vals[0]} tier={rep.get('mode')} (stock "
                f"{recs[-1].get('stock_value')})"
            )
        if lv == registry.L9:
            recs = by_kind.get("subbatch") or []
            want = int(rep.get("subbatch") or modes.SUBBATCH_ROWS)
            vals = sorted({int(r.get("value") or 0) for r in recs})
            if not recs:
                partial.append(lv)
                reasons[lv] = "the run did not report setting the sub-batch size"
                continue
            if vals != [want]:
                partial.append(lv)
                reasons[lv] = f"the sub-batch size was {vals}, expected {want}"
                continue
            how += (
                f"; subbatch record(s): {len(recs)} compiled length(s) at {want} rows per chunk (stock "
                f"{recs[-1].get('stock_value')}; source {recs[-1].get('source')}; {recs[-1].get('policy')})"
            )
        if lv == registry.TRIMUL:
            cens = by_kind.get("pairstack") or []
            last = cens[-1] if cens else {}
            if not cens:
                partial.append(lv)
                reasons[lv] = "the run did not report using trimul_chunk"
                continue
            tc = last.get("trimul_chunk") or {}
            if not tc:
                partial.append(lv)
                reasons[lv] = "trimul_chunk was not enabled"
                continue
            eng, dis = int(tc.get("engaged_traces") or 0), int(tc.get("disengaged_traces") or 0)
            how += (
                f"; pairstack census ({len(cens)} record(s)): rows={tc.get('rows')} "
                f"min_residues={tc.get('min_residues')} producer={tc.get('producer')} "
                + (
                    f"engaged_traces={eng} disengaged_traces={dis}"
                    if eng
                    else (
                        f"armed, disengaged on every compiled length (traces {dis}: below "
                        f"{tc.get('min_residues')} residues)"
                    )
                )
            )
        if lv == registry.L1:
            how += "; params_on_device record"
        if lv == registry.L7:
            dones = by_kind.get("precompile_done") or []
            if not dones:
                partial.append(lv)
                reasons[lv] = "the run did not report precompiling"
                continue
            shapes = by_kind.get("precompile_shape") or []
            how += (
                f"; precompile_done record (n_shapes={dones[0].get('n_shapes')} "
                f"threads={dones[0].get('threads')} dt={dones[0].get('dt')}"
                + (
                    (
                        f" streaming=1 first_alone=1 background={dones[0].get('threads')} "
                        f"requested={dones[0].get('requested')} host_cpus={dones[0].get('host_cpus')} "
                        f"dt_first={dones[0].get('dt_first')}"
                    )
                    if dones[0].get('streaming')
                    else ""
                )
                + "); "
                f"programs prepared ahead of the loop: {[(r.get('L_compiled'), r.get('source')) for r in shapes]}"
            )
        evidence[lv] = how
    return {
        "levers_applied": [lv for lv in planned if lv not in partial and lv not in superseded_by],
        "partial": partial,
        "partial_reasons": reasons,
        "evidence": evidence,
        "superseded": superseded_by,
        "partial_detection": f"{source} (the driver's own records)",
    }
